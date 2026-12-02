import gc
import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
import pprint
from functools import partial
import lightning.pytorch as pl
from torchmetrics.classification import BinaryJaccardIndex, F1Score, BinaryPrecisionRecallCurve

from sam.segment_anything.modeling.image_encoder import ImageEncoderViT
from sam.segment_anything.modeling.common import LayerNorm2d
from pathlib import Path
import sys

EXTENSIONS_DIR = Path(__file__).resolve().parents[1] / "extensions"
if str(EXTENSIONS_DIR) not in sys.path:
    sys.path.insert(0, str(EXTENSIONS_DIR))
from node_diagnostics import node_set_discrepancy
from on_policy_nodes import build_on_policy_targets
from multiscale_toponet import (
    AsymmetricRoadDecoderHead,
    EndpointLocalContext,
    FineFeatureSpatialAdapter,
    HighResStemSkip,
    MultiWidthBilinearCorridor,
    PairScaleFusion,
    ViTMidFeatureAdapter,
    apply_mask_gap_occlusion,
    bilinear_sample_nodes,
    decode_map_multiscale,
    decode_map_multiscale_residual,
    resolve_fine_channels,
    select_fine_feature_map,
    soft_cldice_loss,
    soft_dice_loss,
)


def vectorized_extendline(points1, points2, mask_road, extend_length=8):
    """
    Vectorized extraction of road mask corridor features between points1 and points2.
    points1: [B, N, 2] (x, y) coordinates
    points2: [B, N, 2] (x, y) coordinates
    mask_road: [B, H, W] dense road probability mask
    Returns: [B, N, 150] sampled corridor features
    """
    B, N, _ = points1.shape
    H, W = mask_road.shape[-2:]
    device = points1.device

    p1_float = points1.float()
    p2_float = points2.float()
    directions = p2_float - p1_float
    lengths = torch.norm(directions, dim=-1, keepdim=True)
    lengths = torch.clamp(lengths, min=1e-8)
    directions_norm = directions / lengths

    extended_A = torch.round(p1_float - directions_norm * extend_length).long()
    extended_B = torch.round(p2_float + directions_norm * extend_length).long()

    extended_A[..., 0] = extended_A[..., 0].clamp(0, W - 1)
    extended_A[..., 1] = extended_A[..., 1].clamp(0, H - 1)
    extended_B[..., 0] = extended_B[..., 0].clamp(0, W - 1)
    extended_B[..., 1] = extended_B[..., 1].clamp(0, H - 1)

    p1_long = torch.round(points1).long()
    p2_long = torch.round(points2).long()
    p1_long[..., 0] = p1_long[..., 0].clamp(0, W - 1)
    p1_long[..., 1] = p1_long[..., 1].clamp(0, H - 1)
    p2_long[..., 0] = p2_long[..., 0].clamp(0, W - 1)
    p2_long[..., 1] = p2_long[..., 1].clamp(0, H - 1)

    def sample_line_points(start_pts, end_pts, num_pts):
        vals = torch.linspace(0, 1, steps=num_pts, device=device).view(1, 1, -1)
        x_start = start_pts[..., 0].unsqueeze(-1)
        y_start = start_pts[..., 1].unsqueeze(-1)
        x_end = end_pts[..., 0].unsqueeze(-1)
        y_end = end_pts[..., 1].unsqueeze(-1)

        xi = torch.clamp((x_start + (x_end - x_start) * vals).long(), 0, W - 1)
        yi = torch.clamp((y_start + (y_end - y_start) * vals).long(), 0, H - 1)

        xi_p1 = torch.clamp(xi + 1, 0, W - 1)
        yi_p1 = torch.clamp(yi + 1, 0, H - 1)

        x_final = torch.cat([xi, xi, xi_p1], dim=-1)
        y_final = torch.cat([yi, yi_p1, yi], dim=-1)
        return x_final, y_final

    x1, y1 = sample_line_points(extended_A, p1_long, 15)  # 45 points
    x2, y2 = sample_line_points(p1_long, p2_long, 20)      # 60 points
    x3, y3 = sample_line_points(p2_long, extended_B, 15)   # 45 points

    x_all = torch.cat([x1, x2, x3], dim=-1) # [B, N, 150]
    y_all = torch.cat([y1, y2, y3], dim=-1) # [B, N, 150]

    b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, N, 150)
    # mask_road is [B, H, W] indexed as [b, y, x]
    corridor_features = mask_road[b_idx, y_all, x_all] # [B, N, 150]
    return corridor_features


def vectorized_curve_samples(points1, points2, mask_road, orientation, extend_length=8,
                             num_points=150, tangent_scale=0.5):
    """Sample road evidence along cubic Hermite curves using endpoint tangents."""
    _, _, height, width = orientation.shape
    p0, p1 = points1.float(), points2.float()
    chord = p1 - p0
    length = torch.linalg.vector_norm(chord, dim=-1, keepdim=True).clamp_min(1.0)
    chord_dir = chord / length

    def sample_tangent(points):
        grid = torch.stack([(points[..., 0] + 0.5) * 2 / width - 1,
                            (points[..., 1] + 0.5) * 2 / height - 1], dim=-1).unsqueeze(2)
        values = F.grid_sample(orientation, grid, mode="bilinear", padding_mode="border",
                               align_corners=False).squeeze(-1).transpose(1, 2)
        return F.normalize(torch.nan_to_num(values), dim=-1, eps=1e-6)

    tangent0, tangent1 = sample_tangent(p0), sample_tangent(p1)
    tangent0 = tangent0 * torch.where((tangent0 * chord_dir).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    tangent1 = tangent1 * torch.where((tangent1 * chord_dir).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    m0, m1 = tangent0 * length * tangent_scale, tangent1 * length * tangent_scale

    extension = float(extend_length) / length
    t = torch.linspace(0, 1, num_points, device=points1.device, dtype=points1.dtype)
    t = t.view(1, 1, -1) * (1 + 2 * extension) - extension
    t2, t3 = t * t, t * t * t
    h00, h10 = 2*t3 - 3*t2 + 1, t3 - 2*t2 + t
    h01, h11 = -2*t3 + 3*t2, t3 - t2
    curve = (h00.unsqueeze(-1) * p0.unsqueeze(2) + h10.unsqueeze(-1) * m0.unsqueeze(2) +
             h01.unsqueeze(-1) * p1.unsqueeze(2) + h11.unsqueeze(-1) * m1.unsqueeze(2))
    curve[..., 0].clamp_(0, width - 1)
    curve[..., 1].clamp_(0, height - 1)
    grid = torch.stack([(curve[..., 0] + 0.5) * 2 / width - 1,
                        (curve[..., 1] + 0.5) * 2 / height - 1], dim=-1)
    road_values = F.grid_sample(mask_road.unsqueeze(1), grid, mode="bilinear",
                                padding_mode="border", align_corners=False)
    return road_values.squeeze(1)


def vectorized_node_resampling(sample_points, mask_scores, radius=2, mode="argmax", temperature=0.1):
    """
    Vectorized Node-Guided Resampling: snaps candidate nodes to local maxima
    in a radius of 2 pixels on predicted mask heatmap.
    sample_points: [B, N, 2] (x, y)
    mask_scores: [B, 2, H, W] (keypoint, road)
    Returns: new_points: [B, N, 2]
    """
    if mode not in {"argmax", "softmax"}:
        return sample_points
    if mode == "softmax" and temperature <= 0:
        raise ValueError("resampling temperature must be positive")

    B, N, _ = sample_points.shape
    H, W = mask_scores.shape[-2:]
    device = sample_points.device

    # Offsets within Euclidean radius <= radius
    coords = torch.arange(-radius, radius + 1, device=device)
    gy, gx = torch.meshgrid(coords, coords, indexing='ij')
    offsets = torch.stack([gx.flatten(), gy.flatten()], dim=-1)
    valid_offsets = offsets[offsets[:, 0] ** 2 + offsets[:, 1] ** 2 <= radius ** 2] # [13, 2]
    num_cand = valid_offsets.shape[0]
    center_idx = (valid_offsets == 0).all(dim=-1).nonzero(as_tuple=True)[0].item()

    centers = torch.round(sample_points).long()
    cand_coords = centers.unsqueeze(2) + valid_offsets.unsqueeze(0).unsqueeze(0)
    cand_x = cand_coords[..., 0]
    cand_y = cand_coords[..., 1]
    in_bounds = (cand_x >= 0) & (cand_x < W) & (cand_y >= 0) & (cand_y < H)
    cand_x = cand_x.clamp(0, W - 1)
    cand_y = cand_y.clamp(0, H - 1)

    mask_sum = mask_scores[:, 0] + mask_scores[:, 1] # [B, H, W]
    b_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, N, num_cand)
    cand_scores = mask_sum[b_idx, cand_y, cand_x].detach() # [B, N, 13]
    cand_scores = cand_scores.masked_fill(~in_bounds, -1e4)

    zero_mask = (sample_points[..., 0] == 0) & (sample_points[..., 1] == 0)

    if mode == "softmax":
        max_scores = cand_scores.max(dim=-1, keepdim=True).values
        scaled = (cand_scores - max_scores) / float(temperature)
        probs = torch.softmax(scaled.float(), dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
        prob_sum = probs.sum(dim=-1, keepdim=True)
        zero_sum = (prob_sum <= 0) | zero_mask.unsqueeze(-1)
        probs = probs.masked_fill(zero_sum, 0.0)
        probs[..., center_idx] = torch.where(zero_sum.squeeze(-1), torch.ones_like(probs[..., center_idx]), probs[..., center_idx])
        probs = probs / probs.sum(dim=-1, keepdim=True)
        best_idx = torch.multinomial(probs.reshape(-1, num_cand), 1).view(B, N, 1)
    else:
        best_idx = torch.argmax(cand_scores, dim=-1, keepdim=True)
    best_x = torch.gather(cand_x, 2, best_idx).squeeze(-1).float()
    best_y = torch.gather(cand_y, 2, best_idx).squeeze(-1).float()
    new_points = torch.stack([best_x, best_y], dim=-1)

    # Preserve zero / padding nodes
    new_points[zero_mask] = sample_points[zero_mask]
    return new_points


class BilinearSamplerPlus(nn.Module):
    def __init__(self, config):
        super(BilinearSamplerPlus, self).__init__()
        self.config = config

    def forward(self, feature_maps, sample_points, mask_scores=None, resample=True):
        """
        feature_maps: [B, D, H, W]
        sample_points: [B, N_points, 2]
        mask_scores: [B, 2, H, W]
        """
        B, D, H, W = feature_maps.shape
        patch_size = self.config.PATCH_SIZE

        resample_mode = self.config.get("RESAMPLE_MODE", "none")
        if resample and mask_scores is not None and resample_mode != "none":
            new_points = vectorized_node_resampling(
                sample_points, mask_scores,
                radius=int(self.config.get("RESAMPLE_RADIUS", 2)),
                mode=resample_mode,
                temperature=float(self.config.get("RESAMPLE_TEMP", 0.1)),
            )
        else:
            new_points = sample_points

        # Sample target features at new_points
        norm_new = (new_points / patch_size) * 2.0 - 1.0
        norm_new = norm_new.unsqueeze(2) # [B, N, 1, 2]
        sampled_tgt = F.grid_sample(feature_maps, norm_new, mode='bilinear', align_corners=False)
        sampled_tgt = sampled_tgt.squeeze(dim=-1).permute(0, 2, 1) # [B, N, D]

        # Sample source features at original sample_points
        norm_orig = (sample_points / patch_size) * 2.0 - 1.0
        norm_orig = norm_orig.unsqueeze(2)
        sampled_src = F.grid_sample(feature_maps, norm_orig, mode='bilinear', align_corners=False)
        sampled_src = sampled_src.squeeze(dim=-1).permute(0, 2, 1) # [B, N, D]

        return sampled_tgt, new_points, sampled_src


class TopoNetPlus(nn.Module):
    def __init__(self, config, feature_dim):
        super(TopoNetPlus, self).__init__()
        self.config = config
        self.hidden_dim = 128
        self.heads = 4
        self.num_attn_layers = 3
        self.corridor_dim = 150 # 45 + 60 + 45 corridor points
        self.offset_dim = 2

        self.feature_proj = nn.Linear(feature_dim, self.hidden_dim)
        # 2 * hidden_dim (src + tgt) + corridor_dim (150) + offset_dim (2) = 408
        self.pair_proj = nn.Linear(2 * self.hidden_dim + self.corridor_dim + self.offset_dim, self.hidden_dim)

        zero_init = bool(config.get("RESIDUAL_ZERO_INIT", True))
        self.pair_scale_fusion = None
        if config.get("MULTISCALE_PAIR_EVIDENCE", False):
            fine_dim = resolve_fine_channels(config.get("MULTISCALE_FINE_STRIDE", 4))
            self.pair_scale_fusion = PairScaleFusion(
                fine_dim=fine_dim,
                hidden_dim=self.hidden_dim,
                neighbor_radius=float(config.get("NEIGHBOR_RADIUS", 64)),
                zero_init=zero_init,
            )

        self.ms_corridor = None
        if config.get("MULTISCALE_CORRIDOR", False):
            widths = tuple(config.get("CORRIDOR_WIDTHS", (0.0, 2.5, 5.5)))
            self.ms_corridor = MultiWidthBilinearCorridor(
                hidden_dim=self.hidden_dim,
                extend_length=float(config.get("EXTEND_LENGTH", 8)),
                num_steps=int(config.get("CORRIDOR_STEPS", 32)),
                widths=widths,
                include_keypoint=bool(config.get("CORRIDOR_INCLUDE_KEYPOINT", True)),
                zero_init=zero_init,
            )

        self.endpoint_ctx = None
        if config.get("ENDPOINT_CONTEXT", False):
            radii = tuple(config.get("ENDPOINT_CTX_RADII", (4.0, 10.0)))
            self.endpoint_ctx = EndpointLocalContext(
                hidden_dim=self.hidden_dim,
                radii=radii,
                zero_init=zero_init,
            )

        self.last_scale_gate_mean = None

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.heads,
            dim_feedforward=self.hidden_dim,
            dropout=0.1,
            activation='relu',
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_attn_layers)
        self.output_proj = nn.Linear(self.hidden_dim, 1)

    def forward(self, points, point_features, points_o, point_features_o, pairs, pairs_valid,
                mask_scores, orientation_scores=None, fine_features=None, fine_features_o=None):
        """
        points: [B, N_points, 2] (resampled target points)
        point_features: [B, N_points, D]
        points_o: [B, N_points, 2] (original source points)
        point_features_o: [B, N_points, D]
        pairs: [B, N_samples, N_pairs, 2]
        pairs_valid: [B, N_samples, N_pairs]
        mask_scores: [B, 2, H, W]
        """
        batch_size, n_samples, n_pairs, _ = pairs.shape
        pairs = pairs.view(batch_size, -1, 2)
        batch_indices = torch.arange(batch_size, device=points.device).view(-1, 1).expand(-1, n_samples * n_pairs)

        # Feature projections
        proj_features_o = F.relu(self.feature_proj(point_features_o))
        proj_features = F.relu(self.feature_proj(point_features))

        src_features = proj_features_o[batch_indices, pairs[:, :, 0]]
        tgt_features = proj_features[batch_indices, pairs[:, :, 1]]

        src_points = points_o[batch_indices, pairs[:, :, 0]]
        tgt_points = points[batch_indices, pairs[:, :, 1]]

        # Corridor road mask features
        mask_road = mask_scores[:, 1, :, :] # [B, H, W]
        if self.config.get("CURVED_EVIDENCE", False):
            if orientation_scores is None:
                raise ValueError("curved evidence requires predicted orientation maps")
            line_features = vectorized_curve_samples(
                src_points, tgt_points, mask_road, orientation_scores,
                extend_length=int(self.config.get("EXTEND_LENGTH", 8)),
                num_points=self.corridor_dim,
                tangent_scale=float(self.config.get("CURVE_TANGENT_SCALE", 0.5)),
            )
        else:
            line_features = vectorized_extendline(
                src_points, tgt_points, mask_road,
                extend_length=int(self.config.get("EXTEND_LENGTH", 8)),
            )
        offset_x = tgt_points.float() - src_points.float()

        # Pair features: [B, N_samples * N_pairs, 256 + 150 + 2 = 408]
        pair_features = torch.cat([src_features, tgt_features, line_features, offset_x], dim=-1)
        pair_features = F.relu(self.pair_proj(pair_features))

        if self.pair_scale_fusion is not None:
            if fine_features is None:
                raise ValueError("MULTISCALE_PAIR_EVIDENCE requires fine_features")
            fine_src_in = fine_features if fine_features_o is None else fine_features_o
            proj_fine_o = self.pair_scale_fusion.project_nodes(fine_src_in)
            proj_fine = proj_fine_o if fine_features_o is None else self.pair_scale_fusion.project_nodes(fine_features)
            src_fine = proj_fine_o[batch_indices, pairs[:, :, 0]]
            tgt_fine = proj_fine[batch_indices, pairs[:, :, 1]]
            pair_features, scale_gate = self.pair_scale_fusion(pair_features, src_fine, tgt_fine, offset_x)
            self.last_scale_gate_mean = float(scale_gate.detach().mean().cpu())
        else:
            self.last_scale_gate_mean = None

        if self.ms_corridor is not None:
            pair_features = pair_features + self.ms_corridor(src_points, tgt_points, mask_scores)

        if self.endpoint_ctx is not None:
            pair_features = pair_features + self.endpoint_ctx(src_points, tgt_points, mask_scores)

        pair_features = pair_features.view(batch_size * n_samples, n_pairs, -1)
        pairs_valid = pairs_valid.view(batch_size * n_samples, n_pairs)

        # Prevent all-invalid NaNs
        all_invalid_pair_mask = torch.eq(torch.sum(pairs_valid, dim=-1), 0).unsqueeze(-1)
        pairs_valid = torch.logical_or(pairs_valid, all_invalid_pair_mask)
        padding_mask = ~pairs_valid

        pair_features = self.transformer_encoder(pair_features, src_key_padding_mask=padding_mask)

        _, actual_n_pairs, _ = pair_features.shape
        pair_features = pair_features.view(batch_size, n_samples, actual_n_pairs, -1)
        logits = self.output_proj(pair_features)
        scores = torch.sigmoid(logits)
        return logits, scores


class SAMRoadplus(pl.LightningModule):
    """SAM-Road++ Model for vectorized road graph extraction"""
    def __init__(self, config):
        super().__init__()
        self.config = config

        encoder_embed_dim = 768
        encoder_depth = 12
        encoder_num_heads = 12
        encoder_global_attn_indexes = [2, 5, 8, 11]
        prompt_embed_dim = 256
        image_size = config.PATCH_SIZE
        self.image_size = image_size
        vit_patch_size = 16
        encoder_output_dim = prompt_embed_dim

        self.register_buffer("pixel_mean", torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1), False)

        # 1. ViT-B Image Encoder
        self.image_encoder = ImageEncoderViT(
            depth=encoder_depth,
            embed_dim=encoder_embed_dim,
            img_size=image_size,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=encoder_num_heads,
            patch_size=vit_patch_size,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=encoder_global_attn_indexes,
            window_size=14,
            out_chans=prompt_embed_dim
        )

        # 2. Map Decoder
        activation = nn.GELU
        self.map_decoder = nn.Sequential(
            nn.ConvTranspose2d(encoder_output_dim, 128, kernel_size=2, stride=2),
            LayerNorm2d(128),
            activation(),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            activation(),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            activation(),
            nn.ConvTranspose2d(32, 4 if config.get("CURVED_EVIDENCE", False) else 2,
                               kernel_size=2, stride=2),
        )

        # 3. TopoNet++
        self.bilinear_sampler = BilinearSamplerPlus(config)
        self.topo_net = TopoNetPlus(config, 256)

        self.fine_spatial_adapter = None
        if (config.get("MULTISCALE_PAIR_EVIDENCE", False) or config.get("DECODER_FINE_MIX", False)) and config.get("FINE_SPATIAL_MIX", False):
            fine_ch = resolve_fine_channels(config.get("MULTISCALE_FINE_STRIDE", 4))
            self.fine_spatial_adapter = FineFeatureSpatialAdapter(fine_ch)

        zero_init = bool(config.get("RESIDUAL_ZERO_INIT", True))
        self.high_res_stem = None
        if config.get("HIGH_RES_STEM", False):
            self.high_res_stem = HighResStemSkip(in_chans=3, zero_init=zero_init)

        self.decoupled_road_head = None
        if config.get("DECOUPLED_ROAD_HEAD", False):
            self.decoupled_road_head = AsymmetricRoadDecoderHead(
                mid_dim=prompt_embed_dim,
                detach_base=bool(config.get("DETACH_ROAD_BASE", True)),
                zero_init=zero_init,
            )

        raw_mid_blocks = config.get("VIT_MID_BLOCKS", None)
        vit_mid_idx = config.get("VIT_MID_BLOCK_IDX", None)
        if raw_mid_blocks:
            self.vit_mid_block_indices = [int(i) for i in raw_mid_blocks]
        elif vit_mid_idx is not None:
            self.vit_mid_block_indices = [int(vit_mid_idx)]
        else:
            self.vit_mid_block_indices = []
        self.vit_mid_block_idx = self.vit_mid_block_indices[0] if self.vit_mid_block_indices else None

        self.vit_mid_adapter = None
        self.vit_mid_extra_adapters = nn.ModuleDict()
        for idx_pos, blk_idx in enumerate(self.vit_mid_block_indices):
            if not (0 <= blk_idx < encoder_depth):
                raise ValueError(f"VIT_MID_BLOCK_IDX must be in [0, {encoder_depth - 1}], got {blk_idx}")
            adapter = ViTMidFeatureAdapter(
                in_dim=encoder_embed_dim,
                out_dim=prompt_embed_dim,
                zero_init=zero_init,
            )
            if idx_pos == 0:
                self.vit_mid_adapter = adapter
            else:
                self.vit_mid_extra_adapters[str(blk_idx)] = adapter

        # 4. Metrics & Loss
        self.mask_criterion = nn.BCEWithLogitsLoss()
        self.topo_criterion = nn.BCEWithLogitsLoss(reduction='none')

        self.keypoint_iou = BinaryJaccardIndex()
        self.road_iou = BinaryJaccardIndex()
        self.topo_f1 = F1Score(task='binary', threshold=0.5, ignore_index=-1)

        self.keypoint_pr_curve = BinaryPrecisionRecallCurve()
        self.road_pr_curve = BinaryPrecisionRecallCurve()
        self.topo_pr_curve = BinaryPrecisionRecallCurve()
        self._node_diagnostic_values = []

        self.matched_param_names = set()
        self._load_pretrained_checkpoint(config.get("SAM_CKPT_PATH", None))

    def _load_pretrained_checkpoint(self, ckpt_path):
        if not ckpt_path:
            return
        print(f"Loading checkpoint weights from: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)

        matched_names = []
        state_dict_to_load = {}

        for k, v in self.named_parameters():
            if k in state_dict:
                if v.shape == state_dict[k].shape:
                    matched_names.append(k)
                    state_dict_to_load[k] = state_dict[k]
                elif k == "topo_net.pair_proj.weight":
                    # Weight surgery for pair_proj: [128, 258] -> [128, 408]
                    print(f"Applying warm-start weight surgery on {k}: {state_dict[k].shape} -> {v.shape}")
                    with torch.no_grad():
                        surged_weight = torch.randn_like(v) * 0.01
                        old_w = state_dict[k]
                        surged_weight[:, :256] = old_w[:, :256] # src + tgt
                        surged_weight[:, -2:] = old_w[:, -2:]   # offset
                    state_dict_to_load[k] = surged_weight
                    matched_names.append(k)
                elif k in {"map_decoder.7.weight", "map_decoder.7.bias"}:
                    # Preserve pretrained keypoint/road channels when adding extra output heads (e.g. orientation).
                    with torch.no_grad():
                        patched = torch.randn_like(v) * 0.01 if v.ndim > 1 else torch.zeros_like(v)
                        old_w = state_dict[k]
                        if v.ndim == 4 and v.shape[0] == old_w.shape[0] and old_w.shape[1] < v.shape[1]:
                            patched[:, :old_w.shape[1], :, :] = old_w
                        elif v.ndim == 1 and old_w.shape[0] < v.shape[0]:
                            patched[:old_w.shape[0]] = old_w
                        else:
                            continue
                    state_dict_to_load[k] = patched
                    matched_names.append(k)

        self.load_state_dict(state_dict_to_load, strict=False)
        self.matched_param_names = set(matched_names)
        print(f"Successfully warm-started {len(matched_names)} parameter tensors from {ckpt_path}")
        del ckpt, state_dict, state_dict_to_load
        gc.collect()

    def _encode_image(self, x):
        if self.vit_mid_adapter is None:
            image_embeddings = self.image_encoder(x)
            return image_embeddings, image_embeddings, None

        feats = self.image_encoder.patch_embed(x)
        if self.image_encoder.pos_embed is not None:
            feats = feats + self.image_encoder.pos_embed
        target_blocks = set(self.vit_mid_block_indices)
        captured = {}
        for idx, blk in enumerate(self.image_encoder.blocks):
            feats = blk(feats)
            if idx in target_blocks:
                captured[idx] = feats
        image_embeddings = self.image_encoder.neck(feats.permute(0, 3, 1, 2))
        mid_res = self.vit_mid_adapter(captured[self.vit_mid_block_indices[0]])
        for blk_idx in self.vit_mid_block_indices[1:]:
            mid_res = mid_res + self.vit_mid_extra_adapters[str(blk_idx)](captured[blk_idx])
        if self.config.get("VIT_MID_TO_DECODER", False):
            image_embeddings = image_embeddings + mid_res
            topo_embeddings = image_embeddings
        else:
            topo_embeddings = image_embeddings + mid_res
        return image_embeddings, topo_embeddings, mid_res

    def _decode_maps(self, image_embeddings, normalized_x=None, mid_res=None):
        stem_residuals = self.high_res_stem(normalized_x) if self.high_res_stem is not None else None
        use_pair_ms = bool(self.config.get("MULTISCALE_PAIR_EVIDENCE", False))
        decoder_fine_mix = bool(self.config.get("DECODER_FINE_MIX", False))
        if self.decoupled_road_head is not None:
            base_output, decoder_feats = decode_map_multiscale(self.map_decoder, image_embeddings)
            road_residual, fine_road_s4 = self.decoupled_road_head(
                decoder_feats["4"], decoder_feats["2"],
                stem_residuals=stem_residuals, mid_res=mid_res,
            )
            road_logits = base_output[:, 1:2] + road_residual
            if base_output.shape[1] > 2:
                decoder_output = torch.cat([base_output[:, 0:1], road_logits, base_output[:, 2:]], dim=1)
            else:
                decoder_output = torch.cat([base_output[:, 0:1], road_logits], dim=1)
            if not use_pair_ms:
                return decoder_output, None
            fine_stride = self.config.get("MULTISCALE_FINE_STRIDE", 4)
            fine_map = fine_road_s4 if str(fine_stride) == "4" else select_fine_feature_map(decoder_feats, fine_stride)
            if self.fine_spatial_adapter is not None:
                fine_map = self.fine_spatial_adapter(fine_map)
            return decoder_output, fine_map

        if not (use_pair_ms or stem_residuals is not None or decoder_fine_mix):
            return self.map_decoder(image_embeddings), None

        if stem_residuals is not None or decoder_fine_mix:
            decoder_output, decoder_feats = decode_map_multiscale_residual(
                self.map_decoder,
                image_embeddings,
                stem_residuals=stem_residuals,
                fine_spatial_adapter=self.fine_spatial_adapter,
                decoder_fine_mix=decoder_fine_mix,
            )
        else:
            decoder_output, decoder_feats = decode_map_multiscale(self.map_decoder, image_embeddings)

        if not use_pair_ms:
            return decoder_output, None
        fine_stride = self.config.get("MULTISCALE_FINE_STRIDE", 4)
        fine_map = select_fine_feature_map(decoder_feats, fine_stride)
        if self.fine_spatial_adapter is not None and not (decoder_fine_mix and str(fine_stride) == "4"):
            fine_map = self.fine_spatial_adapter(fine_map)
        return decoder_output, fine_map

    def forward(self, rgb, graph_points, pairs, valid, gt_graph_points=None, gt_graph_edges=None):
        # rgb: [B, H, W, C]
        x = rgb.permute(0, 3, 1, 2)
        x = (x - self.pixel_mean) / self.pixel_std
        image_embeddings, topo_embeddings, mid_res = self._encode_image(x) # [B, 256, h, w]

        decoder_output, fine_map = self._decode_maps(image_embeddings, normalized_x=x, mid_res=mid_res)
        mask_logits = decoder_output[:, :2]
        orientation_scores = (F.normalize(decoder_output[:, 2:4], dim=1, eps=1e-6)
                              if self.config.get("CURVED_EVIDENCE", False) else None)
        mask_scores = torch.sigmoid(mask_logits) # [B, 2, H, W]

        active_points, active_pairs, active_valid = graph_points, pairs, valid
        active_connected = None
        if (self.training and self.config.get("NMS_GT_TRAINING_NODES", False)
                and gt_graph_points is not None and gt_graph_edges is not None):
            generated = []
            mask_cpu = mask_scores.detach().float().cpu().numpy()
            points_cpu = gt_graph_points.detach().cpu().numpy()
            edges_cpu = gt_graph_edges.detach().cpu().numpy()
            for batch_idx in range(len(mask_cpu)):
                generated.append(build_on_policy_targets(
                    mask_cpu[batch_idx], points_cpu[batch_idx], edges_cpu[batch_idx], self.config
                ))
            max_nodes = max(len(item[0]) for item in generated)
            active_points = torch.stack([
                torch.cat([torch.as_tensor(item[0], device=rgb.device, dtype=graph_points.dtype),
                           torch.zeros(max_nodes - len(item[0]), 2, device=rgb.device, dtype=graph_points.dtype)], dim=0)
                for item in generated
            ])
            active_pairs = torch.as_tensor(np.stack([item[1] for item in generated]), device=rgb.device, dtype=pairs.dtype)
            active_connected = torch.as_tensor(np.stack([item[2] for item in generated]), device=rgb.device, dtype=torch.bool)
            active_valid = torch.as_tensor(np.stack([item[3] for item in generated]), device=rgb.device, dtype=torch.bool)

        point_jitter = float(self.config.get("TOPO_POINT_JITTER", 0.0))
        if self.training and point_jitter > 0.0 and not self.config.get("NMS_GT_TRAINING_NODES", False):
            non_zero = (active_points.abs().sum(dim=-1, keepdim=True) > 0)
            noise = torch.randn_like(active_points.float()) * point_jitter
            active_points = torch.where(
                non_zero,
                (active_points.float() + noise).clamp(0.0, float(self.image_size - 1)),
                active_points.float(),
            ).to(active_points.dtype)

        # Resample nodes and extract target/source features
        do_resample = (
            self.training and not self.config.get("NMS_GT_TRAINING_NODES", False)
            and self.config.get("RESAMPLE_MODE", "none") != "none"
        )
        sampled_tgt, new_points, sampled_src = self.bilinear_sampler(
            topo_embeddings, active_points, mask_scores=mask_scores,
            resample=do_resample,
        )

        if self.config.get("RESAMPLE_SOURCES", False):
            pair_src_points, pair_src_features = new_points, sampled_tgt
        else:
            pair_src_points, pair_src_features = active_points, sampled_src

        fine_tgt = fine_src = None
        if fine_map is not None:
            fine_tgt = bilinear_sample_nodes(fine_map, new_points, self.image_size)
            if self.config.get("RESAMPLE_SOURCES", False) or not do_resample:
                fine_src = fine_tgt
            else:
                fine_src = bilinear_sample_nodes(fine_map, pair_src_points, self.image_size)

        topo_mask_scores = mask_scores
        gap_aug_prob = float(self.config.get("MASK_GAP_AUG_PROB", 0.0))
        if self.training and gap_aug_prob > 0.0:
            topo_mask_scores = apply_mask_gap_occlusion(
                mask_scores,
                prob=gap_aug_prob,
                road_focused=bool(self.config.get("MASK_GAP_ROAD_FOCUSED", False)),
            )

        topo_logits, topo_scores = self.topo_net(
            new_points, sampled_tgt, pair_src_points, pair_src_features,
            active_pairs, active_valid,
            topo_mask_scores, orientation_scores,
            fine_features=fine_tgt, fine_features_o=fine_src,
        )

        mask_logits = mask_logits.permute(0, 2, 3, 1)
        mask_scores = mask_scores.permute(0, 2, 3, 1)
        return (mask_logits, mask_scores, topo_logits, topo_scores, orientation_scores,
                active_points, active_pairs, active_connected, active_valid)

    def _compute_losses(self, mask_logits, gt_masks, topo_logits, topo_gt, valid, orientation_scores, batch):
        mask_bce = self.mask_criterion(mask_logits, gt_masks)
        mask_loss = mask_bce
        road_dice_w = float(self.config.get("ROAD_DICE_WEIGHT", 0.0))
        road_cldice_w = float(self.config.get("ROAD_CLDICE_WEIGHT", 0.0))
        kp_dice_w = float(self.config.get("KP_DICE_WEIGHT", 0.0))

        road_cldice = mask_bce.new_zeros(())
        if road_dice_w > 0.0 or road_cldice_w > 0.0 or kp_dice_w > 0.0:
            logits_bchw = mask_logits.permute(0, 3, 1, 2)
            targets_bchw = gt_masks.permute(0, 3, 1, 2)
            if road_dice_w > 0.0:
                mask_loss = mask_loss + road_dice_w * soft_dice_loss(logits_bchw[:, 1:2], targets_bchw[:, 1:2]).to(mask_loss.dtype)
            if road_cldice_w > 0.0:
                road_cldice = soft_cldice_loss(
                    logits_bchw[:, 1:2], targets_bchw[:, 1:2],
                    iter_=int(self.config.get("CLDICE_ITERS", 3)),
                ).to(mask_loss.dtype)
                mask_loss = mask_loss + road_cldice_w * road_cldice
            if kp_dice_w > 0.0:
                mask_loss = mask_loss + kp_dice_w * soft_dice_loss(logits_bchw[:, 0:1], targets_bchw[:, 0:1]).to(mask_loss.dtype)

        orientation_loss = mask_bce.new_zeros(())
        if orientation_scores is not None:
            orientation_gt = batch["orientation"].permute(0, 3, 1, 2)
            orientation_valid = batch["orientation_valid"]
            alignment = (orientation_scores * orientation_gt).sum(dim=1).abs()
            if orientation_valid.any():
                orientation_loss = (1.0 - alignment)[orientation_valid].mean()

        topo_loss_mask = valid.to(torch.float32)
        topo_targets = topo_gt.unsqueeze(-1).to(torch.float32)
        topo_raw = self.topo_criterion(topo_logits, topo_targets)
        topo_focal_gamma = float(self.config.get("TOPO_FOCAL_GAMMA", 0.0))
        if topo_focal_gamma > 0.0:
            topo_probs = torch.sigmoid(topo_logits.float())
            pt = torch.where(topo_targets > 0.5, topo_probs, 1.0 - topo_probs).clamp(1e-4, 1.0)
            focal_weight = (1.0 - pt) ** topo_focal_gamma
            valid_mask_f = topo_loss_mask.unsqueeze(-1)
            valid_count = torch.clamp(valid_mask_f.sum(), min=1.0)
            focal_mean = (focal_weight * valid_mask_f).sum() / valid_count
            focal_weight = focal_weight / torch.clamp(focal_mean.detach(), min=0.1)
            topo_raw = topo_raw * focal_weight.to(topo_raw.dtype)
        topo_raw = topo_raw * topo_loss_mask.unsqueeze(-1)
        topo_raw = torch.nansum(torch.nansum(topo_raw) / torch.clamp(topo_loss_mask.sum(), min=1.0))
        topo_weight = float(self.config.get("TOPO_LOSS_WEIGHT", 1.0))
        topo_loss = topo_weight * topo_raw

        loss = mask_loss + topo_loss + float(self.config.get("ORIENTATION_LOSS_WEIGHT", 1.0)) * orientation_loss
        return {
            "loss": loss,
            "mask_loss": mask_loss,
            "mask_bce": mask_bce,
            "road_cldice": road_cldice,
            "topo_loss": topo_loss,
            "topo_raw": topo_raw,
            "orientation_loss": orientation_loss,
        }

    def training_step(self, batch, batch_idx):
        rgb = batch['rgb']
        keypoint_mask = batch['keypoint_mask']
        road_mask = batch['road_mask']
        graph_points = batch['graph_points']
        pairs = batch['pairs']
        valid = batch['valid']

        outputs = self(rgb, graph_points, pairs, valid,
                       batch.get("gt_graph_points"), batch.get("gt_graph_edges"))
        (mask_logits, mask_scores, topo_logits, topo_scores, orientation_scores,
         graph_points, pairs, connected_override, valid_override) = outputs
        gt_masks = torch.stack([keypoint_mask, road_mask], dim=3)
        topo_gt = (connected_override if connected_override is not None else batch['connected']).to(torch.int32)
        valid = valid_override if valid_override is not None else valid

        losses = self._compute_losses(mask_logits, gt_masks, topo_logits, topo_gt, valid, orientation_scores, batch)
        loss = losses["loss"]
        if torch.any(torch.isnan(loss)):
            print("NaN detected in loss. Clamping to 0.")
            loss = torch.tensor(0.0, device=loss.device, requires_grad=True)

        self.log('train_mask_loss', losses["mask_loss"], on_step=True, on_epoch=False, prog_bar=True)
        self.log('train_topo_loss', losses["topo_loss"], on_step=True, on_epoch=False, prog_bar=True)
        if orientation_scores is not None:
            self.log('train_orientation_loss', losses["orientation_loss"], on_step=True, on_epoch=False, prog_bar=True)
        self.log('train_loss', loss, on_step=True, on_epoch=False, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        rgb = batch['rgb']
        keypoint_mask = batch['keypoint_mask']
        road_mask = batch['road_mask']
        graph_points = batch['graph_points']
        pairs = batch['pairs']
        valid = batch['valid']

        outputs = self(rgb, graph_points, pairs, valid)
        (mask_logits, mask_scores, topo_logits, topo_scores, orientation_scores,
         graph_points, pairs, _, _) = outputs
        gt_masks = torch.stack([keypoint_mask, road_mask], dim=3)
        topo_gt = batch['connected'].to(torch.int32)

        losses = self._compute_losses(mask_logits, gt_masks, topo_logits, topo_gt, valid, orientation_scores, batch)

        self.log('val_mask_loss', losses["mask_loss"], on_step=False, on_epoch=True, prog_bar=True)
        self.log('val_topo_loss', losses["topo_loss"], on_step=False, on_epoch=True, prog_bar=True)
        if float(self.config.get("ROAD_CLDICE_WEIGHT", 0.0)) > 0.0:
            self.log('val_road_cldice', losses["road_cldice"], on_step=False, on_epoch=True)
            self.log('val_mask_bce', losses["mask_bce"], on_step=False, on_epoch=True)
        if orientation_scores is not None:
            self.log('val_orientation_loss', losses["orientation_loss"], on_step=False, on_epoch=True, prog_bar=True)
        if self.topo_net.last_scale_gate_mean is not None:
            self.log('val_scale_gate_mean', self.topo_net.last_scale_gate_mean, on_step=False, on_epoch=True)
        self.log('val_loss', losses["loss"], on_step=False, on_epoch=True, prog_bar=True)

        self.keypoint_iou.update(mask_scores[..., 0], keypoint_mask)
        self.road_iou.update(mask_scores[..., 1], road_mask)

        valid_int = valid.to(torch.int32)
        topo_gt_masked = (1 - valid_int) * -1 + valid_int * topo_gt
        self.topo_f1.update(topo_scores, topo_gt_masked.unsqueeze(-1))

        every_n = int(self.config.get("NODE_DIAG_EVERY_N_EPOCHS", 5))
        if every_n > 0 and (int(self.current_epoch) + 1) % every_n == 0:
            self._node_diagnostic_values.append(
                node_set_discrepancy(mask_scores, graph_points, self.config,
                                     point_counts=batch.get("graph_point_count"))
            )

    def on_validation_epoch_end(self):
        keypoint_iou = self.keypoint_iou.compute()
        road_iou = self.road_iou.compute()
        topo_f1 = self.topo_f1.compute()
        self.log("keypoint_iou", keypoint_iou)
        self.log("road_iou", road_iou)
        self.log("topo_f1", topo_f1)
        self.keypoint_iou.reset()
        self.road_iou.reset()
        self.topo_f1.reset()
        if self._node_diagnostic_values:
            for key in self._node_diagnostic_values[0]:
                values = [item[key] for item in self._node_diagnostic_values]
                self.log(key, sum(values) / len(values), on_step=False, on_epoch=True)
            self._node_diagnostic_values.clear()

    def infer_masks_and_img_features(self, rgb):
        # rgb: [B, H, W, C]
        x = rgb.permute(0, 3, 1, 2)
        x = (x - self.pixel_mean) / self.pixel_std
        image_embeddings, topo_embeddings, mid_res = self._encode_image(x)
        decoder_output, fine_map = self._decode_maps(image_embeddings, normalized_x=x, mid_res=mid_res)
        mask_scores = torch.sigmoid(decoder_output[:, :2])
        orientation_scores = (F.normalize(decoder_output[:, 2:4], dim=1, eps=1e-6)
                              if self.config.get("CURVED_EVIDENCE", False) else None)
        mask_scores = mask_scores.permute(0, 2, 3, 1) # [B, H, W, 2]
        if fine_map is None and topo_embeddings is image_embeddings:
            return mask_scores, image_embeddings, orientation_scores
        packed_features = {
            "topo": topo_embeddings,
            "fine": (fine_map.half() if fine_map.is_cuda else fine_map) if fine_map is not None else None,
        }
        return mask_scores, packed_features, orientation_scores

    def infer_toponet(self, image_embeddings, graph_points, pairs, valid, mask_scores,
                      orientation_scores=None):
        """
        image_embeddings: [B, D, h, w] or packed dict {"topo": ..., "fine": ...}
        graph_points: [B, N_points, 2]
        pairs: [B, N_samples, N_pairs, 2]
        valid: [B, N_samples, N_pairs]
        mask_scores: [B, 2, H, W]
        """
        if isinstance(image_embeddings, dict):
            topo_embeddings = image_embeddings["topo"]
            fine_map = image_embeddings.get("fine")
        else:
            topo_embeddings = image_embeddings
            fine_map = None

        sampled_tgt, new_points, sampled_src = self.bilinear_sampler(
            topo_embeddings, graph_points, mask_scores=mask_scores, resample=False
        )
        fine_src = bilinear_sample_nodes(fine_map, graph_points, self.image_size) if fine_map is not None else None
        _, topo_scores = self.topo_net(
            graph_points, sampled_src, graph_points, sampled_src, pairs, valid,
            mask_scores, orientation_scores,
            fine_features=fine_src, fine_features_o=fine_src,
        )
        return topo_scores

    def configure_optimizers(self):
        param_dicts = []
        if not self.config.FREEZE_ENCODER:
            encoder_params = {
                'params': [p for k, p in self.image_encoder.named_parameters()],
                'lr': self.config.BASE_LR * self.config.ENCODER_LR_FACTOR,
            }
            param_dicts.append(encoder_params)

        decoder_list = list(self.map_decoder.parameters())
        if self.fine_spatial_adapter is not None:
            decoder_list.extend(self.fine_spatial_adapter.parameters())
        if self.high_res_stem is not None:
            decoder_list.extend(self.high_res_stem.parameters())
        if self.decoupled_road_head is not None:
            decoder_list.extend(self.decoupled_road_head.parameters())
        if self.vit_mid_adapter is not None:
            decoder_list.extend(self.vit_mid_adapter.parameters())
        if len(self.vit_mid_extra_adapters) > 0:
            decoder_list.extend(self.vit_mid_extra_adapters.parameters())

        decoder_params = [{
            'params': decoder_list,
            'lr': self.config.BASE_LR
        }]
        param_dicts += decoder_params

        topo_net_params = [{
            'params': [p for p in self.topo_net.parameters()],
            'lr': self.config.BASE_LR
        }]
        param_dicts += topo_net_params

        optimizer = torch.optim.Adam(param_dicts, lr=self.config.BASE_LR)
        step_lr = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[15, 25], gamma=0.1)
        return {'optimizer': optimizer, 'lr_scheduler': step_lr}
