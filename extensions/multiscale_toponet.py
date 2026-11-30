"""Modular multi-scale pair evidence, corridor, endpoint context, and ViT adapter modules."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from sam.segment_anything.modeling.common import LayerNorm2d


FINE_STRIDE_CHANNELS = {
    "8": 128,
    "4": 64,
    "2": 32,
    "4_2": 96,
}


def resolve_fine_channels(fine_stride):
    key = str(fine_stride)
    if key not in FINE_STRIDE_CHANNELS:
        raise ValueError(f"Unsupported MULTISCALE_FINE_STRIDE={fine_stride!r}; choose from {sorted(FINE_STRIDE_CHANNELS)}")
    return FINE_STRIDE_CHANNELS[key]


def decode_map_multiscale(map_decoder, image_embeddings):
    """Run existing Sequential map_decoder while tapping intermediate decoder scales.

    Preserves the exact parameter names of `map_decoder` so pretrained checkpoints
    load without key remapping.
    """
    feat_s8 = map_decoder[2](map_decoder[1](map_decoder[0](image_embeddings)))
    feat_s4 = map_decoder[4](map_decoder[3](feat_s8))
    feat_s2 = map_decoder[6](map_decoder[5](feat_s4))
    mask_logits = map_decoder[7](feat_s2)
    return mask_logits, {"8": feat_s8, "4": feat_s4, "2": feat_s2}


def select_fine_feature_map(decoder_feats, fine_stride):
    """Select (or upsample-concat) the requested decoder feature map."""
    key = str(fine_stride)
    if key in {"8", "4", "2"}:
        return decoder_feats[key]
    if key == "4_2":
        feat_s2 = decoder_feats["2"]
        feat_s4_up = F.interpolate(decoder_feats["4"], size=feat_s2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([feat_s4_up, feat_s2], dim=1)
    raise ValueError(f"Unsupported MULTISCALE_FINE_STRIDE={fine_stride!r}")


def bilinear_sample_nodes(feature_map, points, patch_size):
    """Sample [B, D, H, W] feature map at [B, N, 2] pixel (x, y) coordinates."""
    norm_pts = ((points.float() / float(patch_size)) * 2.0 - 1.0).unsqueeze(2)
    sampled = F.grid_sample(
        feature_map.float(), norm_pts, mode="bilinear", padding_mode="border", align_corners=False
    )
    return sampled.squeeze(-1).permute(0, 2, 1)


def normalized_pair_geometry(offset_xy, neighbor_radius):
    """Return scale-invariant pair geometry [dx/R, dy/R, dist/R, cos_a, sin_a]."""
    offset = offset_xy.float()
    radius = max(float(neighbor_radius), 1.0)
    dist = torch.linalg.vector_norm(offset, dim=-1, keepdim=True).clamp_min(1e-4)
    return torch.cat([
        offset[..., 0:1] / radius,
        offset[..., 1:2] / radius,
        dist / radius,
        offset[..., 0:1] / dist,
        offset[..., 1:2] / dist,
    ], dim=-1)


class FineFeatureSpatialAdapter(nn.Module):
    """Optional lightweight 3x3 spatial mixing on tapped decoder features."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm = LayerNorm2d(channels)
        self.act = nn.GELU()
        nn.init.zeros_(self.conv.weight)

    def forward(self, x):
        return x + self.act(self.norm(self.conv(x)))


class PairScaleFusion(nn.Module):
    """Pair-conditioned gated residual fusion of fine-scale endpoint features.

    Takes the warm-started coarse pair embedding (`base_pair`) and adds a
    pair-conditioned gated residual computed from fine-resolution endpoint features
    and normalized pair geometry. Zero-initializing the output projection ensures
    step-0 equivalence with the pretrained baseline while propagating gradients
    immediately from step 1.
    """

    def __init__(self, fine_dim, hidden_dim=128, neighbor_radius=64.0, zero_init=True):
        super().__init__()
        self.neighbor_radius = float(neighbor_radius)
        self.fine_node_proj = nn.Sequential(
            nn.Linear(fine_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        # [src_fine, tgt_fine, |src - tgt|, src * tgt, 5-d geom]
        self.fine_pair_mlp = nn.Sequential(
            nn.Linear(4 * hidden_dim + 5, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.scale_gate = nn.Linear(2 * hidden_dim + 5, hidden_dim)
        self.res_proj = nn.Linear(hidden_dim, hidden_dim)
        if zero_init:
            nn.init.zeros_(self.res_proj.weight)
            nn.init.zeros_(self.res_proj.bias)

    def project_nodes(self, fine_node_features):
        return self.fine_node_proj(fine_node_features.float())

    def forward(self, base_pair, src_fine, tgt_fine, offset_xy):
        geom = normalized_pair_geometry(offset_xy, self.neighbor_radius)
        fine_in = torch.cat([
            src_fine,
            tgt_fine,
            torch.abs(src_fine - tgt_fine),
            src_fine * tgt_fine,
            geom,
        ], dim=-1)
        fine_pair = self.fine_pair_mlp(fine_in)
        gate = torch.sigmoid(self.scale_gate(torch.cat([base_pair, fine_pair, geom], dim=-1)))
        fused = base_pair + gate * self.res_proj(fine_pair)
        return fused, gate


class MultiWidthBilinearCorridor(nn.Module):
    """Rotation-invariant multi-width bilinear corridor encoder along candidate chords.

    Replaces discrete integer indexing with smooth bilinear sampling across
    perpendicular offsets {0, +-w1, +-w2, ...} relative to the edge normal,
    preserving symmetry under edge direction reversal and processing longitudinal
    evidence with 1D convolutions to capture road continuity across shadows.
    """

    def __init__(self, hidden_dim=128, extend_length=8.0, num_steps=32,
                 widths=(0.0, 2.5, 5.5), include_keypoint=True, zero_init=True):
        super().__init__()
        self.extend_length = float(extend_length)
        self.num_steps = int(num_steps)
        self.widths = tuple(float(w) for w in widths)
        self.include_keypoint = bool(include_keypoint)

        # For w == 0: 1 channel (center). For w > 0: 3 symmetric channels (mean, min, max).
        ch_per_mask = sum(1 if w == 0.0 else 3 for w in self.widths)
        self.in_channels = ch_per_mask * (2 if self.include_keypoint else 1)

        self.conv = nn.Sequential(
            nn.Conv1d(self.in_channels, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 48, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
        )
        # Pool over 3 longitudinal zones (pre-src, between, post-tgt) with avg+max -> 48*2*3 = 288
        self.mlp = nn.Sequential(
            nn.Linear(48 * 6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.res_proj = nn.Linear(hidden_dim, hidden_dim)
        if zero_init:
            nn.init.zeros_(self.res_proj.weight)
            nn.init.zeros_(self.res_proj.bias)

    def sample_corridor(self, src_points, tgt_points, mask_scores):
        """Sample multi-width mask features [B, N_pairs, C_corr, L]."""
        b, n_pairs, _ = src_points.shape
        _, _, height, width = mask_scores.shape
        p0 = src_points.float()
        p1 = tgt_points.float()
        chord = p1 - p0
        length = torch.linalg.vector_norm(chord, dim=-1, keepdim=True).clamp_min(1.0)
        t_hat = chord / length
        n_hat = torch.stack([-t_hat[..., 1], t_hat[..., 0]], dim=-1)

        u = torch.linspace(0.0, 1.0, self.num_steps, device=p0.device, dtype=torch.float32).view(1, 1, -1)
        s = -self.extend_length + u * (length + 2.0 * self.extend_length)  # [B, N, L]
        center_pts = p0.unsqueeze(2) + s.unsqueeze(-1) * t_hat.unsqueeze(2)  # [B, N, L, 2]

        # Build all lateral offsets so we can run a single batched grid_sample.
        offset_scalars = []
        offset_specs = []
        for w in self.widths:
            if w == 0.0:
                offset_specs.append(("center", len(offset_scalars)))
                offset_scalars.append(0.0)
            else:
                idx_pos = len(offset_scalars)
                offset_scalars.append(w)
                idx_neg = len(offset_scalars)
                offset_scalars.append(-w)
                offset_specs.append(("pair", idx_pos, idx_neg))

        offsets_t = torch.tensor(offset_scalars, device=p0.device, dtype=torch.float32).view(1, 1, 1, -1, 1)
        sample_pts = center_pts.unsqueeze(3) + offsets_t * n_hat.unsqueeze(2).unsqueeze(3)  # [B, N, L, K, 2]

        grid = torch.stack([
            (sample_pts[..., 0] + 0.5) * 2.0 / float(width) - 1.0,
            (sample_pts[..., 1] + 0.5) * 2.0 / float(height) - 1.0,
        ], dim=-1).view(b, n_pairs, self.num_steps * len(offset_scalars), 2)

        src_mask = mask_scores[:, :2] if self.include_keypoint else mask_scores[:, 1:2]
        sampled = F.grid_sample(
            src_mask.float(), grid, mode="bilinear", padding_mode="border", align_corners=False
        )  # [B, C_m, N, L*K]
        c_m = sampled.shape[1]
        sampled = sampled.view(b, c_m, n_pairs, self.num_steps, len(offset_scalars)).permute(0, 2, 1, 4, 3)

        feats = []
        for spec in offset_specs:
            if spec[0] == "center":
                feats.append(sampled[:, :, :, spec[1], :])
            else:
                v_pos = sampled[:, :, :, spec[1], :]
                v_neg = sampled[:, :, :, spec[2], :]
                feats.append(0.5 * (v_pos + v_neg))
                feats.append(torch.minimum(v_pos, v_neg))
                feats.append(torch.maximum(v_pos, v_neg))
        return torch.cat(feats, dim=2)  # [B, N, C_corr, L]

    def forward(self, src_points, tgt_points, mask_scores):
        b, n_pairs, _ = src_points.shape
        corr = self.sample_corridor(src_points, tgt_points, mask_scores)  # [B, N, C_corr, L]
        x = self.conv(corr.view(b * n_pairs, self.in_channels, self.num_steps))  # [B*N, 48, L/2]
        avg_zones = F.adaptive_avg_pool1d(x, 3).flatten(1)
        max_zones = F.adaptive_max_pool1d(x, 3).flatten(1)
        emb = self.mlp(torch.cat([avg_zones, max_zones], dim=-1))
        return self.res_proj(emb).view(b, n_pairs, -1)


class EndpointLocalContext(nn.Module):
    """Edge-oriented local neighborhood context around source and target endpoints.

    Samples an oriented polar stencil (radii 4px and 10px across 8 edge-aligned
    angles plus center) around each endpoint so TopoNet can detect perpendicular
    crossings, parallel alleys, and branch continuation geometry symmetrically.
    """

    def __init__(self, hidden_dim=128, radii=(4.0, 10.0), zero_init=True):
        super().__init__()
        self.radii = tuple(float(r) for r in radii)
        # Per radius: forward(0), back(180), mean/max of +-45, mean/max of +-90, mean/max of +-135 -> 8 values
        # Plus center (1 value) -> 1 + 8 * len(radii) values per mask channel (2 channels)
        per_node_dim = 2 * (1 + 8 * len(self.radii))
        # [u_ctx, v_ctx, |u_ctx - v_ctx|, u_ctx * v_ctx]
        self.mlp = nn.Sequential(
            nn.Linear(4 * per_node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.res_proj = nn.Linear(hidden_dim, hidden_dim)
        if zero_init:
            nn.init.zeros_(self.res_proj.weight)
            nn.init.zeros_(self.res_proj.bias)

        # Precompute unit stencil directions in (t_hat, n_hat):
        # 0: fwd(0), 1: back(180), 2/3: +-45, 4/5: +-90, 6/7: +-135
        angles_deg = [0.0, 180.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0]
        dirs = []
        for r in self.radii:
            for deg in angles_deg:
                rad = math.radians(deg)
                dirs.append((r * math.cos(rad), r * math.sin(rad)))
        self.register_buffer("stencil_local", torch.tensor(dirs, dtype=torch.float32), persistent=False)

    def _encode_endpoint(self, points, fwd_t, fwd_n, mask_scores):
        b, n_pairs, _ = points.shape
        _, _, height, width = mask_scores.shape
        p = points.float()

        # Center + ring points: [B, N, 1 + 8*R, 2]
        local = self.stencil_local.view(1, 1, -1, 2)
        ring_pts = (
            p.unsqueeze(2)
            + local[..., 0:1] * fwd_t.unsqueeze(2)
            + local[..., 1:2] * fwd_n.unsqueeze(2)
        )
        all_pts = torch.cat([p.unsqueeze(2), ring_pts], dim=2)  # [B, N, S, 2]
        s = all_pts.shape[2]

        grid = torch.stack([
            (all_pts[..., 0] + 0.5) * 2.0 / float(width) - 1.0,
            (all_pts[..., 1] + 0.5) * 2.0 / float(height) - 1.0,
        ], dim=-1).view(b, n_pairs * s, 1, 2)

        sampled = F.grid_sample(
            mask_scores[:, :2].float(), grid, mode="bilinear", padding_mode="border", align_corners=False
        ).squeeze(-1).permute(0, 2, 1).view(b, n_pairs, s, 2)  # [B, N, S, 2]

        parts = [sampled[:, :, 0, :]]  # center [B, N, 2]
        offset = 1
        for _ in self.radii:
            ring = sampled[:, :, offset:offset + 8, :]  # [B, N, 8, 2]
            offset += 8
            parts.append(ring[:, :, 0, :])  # forward
            parts.append(ring[:, :, 1, :])  # back
            for i_pos, i_neg in ((2, 3), (4, 5), (6, 7)):
                vp, vn = ring[:, :, i_pos, :], ring[:, :, i_neg, :]
                parts.append(0.5 * (vp + vn))
                parts.append(torch.maximum(vp, vn))
        return torch.cat(parts, dim=-1)  # [B, N, 2 * (1 + 8*R)]

    def forward(self, src_points, tgt_points, mask_scores):
        chord = tgt_points.float() - src_points.float()
        length = torch.linalg.vector_norm(chord, dim=-1, keepdim=True).clamp_min(1.0)
        t_hat = chord / length
        n_hat = torch.stack([-t_hat[..., 1], t_hat[..., 0]], dim=-1)

        # Mirror inward orientation at target so angle=0 always points toward the partner node.
        u_ctx = self._encode_endpoint(src_points, t_hat, n_hat, mask_scores)
        v_ctx = self._encode_endpoint(tgt_points, -t_hat, -n_hat, mask_scores)

        pair_ctx = torch.cat([u_ctx, v_ctx, torch.abs(u_ctx - v_ctx), u_ctx * v_ctx], dim=-1)
        return self.res_proj(self.mlp(pair_ctx))


class ViTMidFeatureAdapter(nn.Module):
    """Selective intermediate ViT block adapter with zero-initialized residual fusion."""

    def __init__(self, in_dim=768, out_dim=256, zero_init=True):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=False),
            LayerNorm2d(out_dim),
            nn.GELU(),
        )
        self.res_conv = nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False)
        if zero_init:
            nn.init.zeros_(self.res_conv.weight)

    def forward(self, mid_bhwc):
        x = mid_bhwc.permute(0, 3, 1, 2)
        return self.res_conv(self.proj(x))


class HighResStemSkip(nn.Module):
    """Lightweight high-resolution RGB stem injecting 2-4 m/px skip features into map_decoder.

    Bypasses the 16x16 ViT patch_embed bottleneck with zero-initialized 1x1 projections
    at stride-4 and stride-2 so step-0 outputs remain identical to the pretrained checkpoint
    while supplying sub-patch street and shadow boundaries during fine-tuning.
    """

    def __init__(self, in_chans=3, zero_init=True):
        super().__init__()
        self.stem_s2 = nn.Sequential(
            nn.Conv2d(in_chans, 32, kernel_size=3, stride=2, padding=1, bias=False),
            LayerNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(32),
            nn.GELU(),
        )
        self.stem_s4 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            LayerNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(64),
            nn.GELU(),
        )
        self.proj_s2 = nn.Conv2d(32, 32, kernel_size=1, bias=False)
        self.proj_s4 = nn.Conv2d(64, 64, kernel_size=1, bias=False)
        if zero_init:
            nn.init.zeros_(self.proj_s2.weight)
            nn.init.zeros_(self.proj_s4.weight)

    def forward(self, x):
        f_s2 = self.stem_s2(x)
        f_s4 = self.stem_s4(f_s2)
        return {"2": self.proj_s2(f_s2), "4": self.proj_s4(f_s4)}


def decode_map_multiscale_residual(
    map_decoder, image_embeddings, stem_residuals=None, fine_spatial_adapter=None, decoder_fine_mix=False
):
    """Run map_decoder while injecting zero-init high-res stem skips and 3x3 spatial mixing."""
    feat_s8 = map_decoder[2](map_decoder[1](map_decoder[0](image_embeddings)))
    feat_s4 = map_decoder[4](map_decoder[3](feat_s8))
    if stem_residuals is not None and "4" in stem_residuals:
        feat_s4 = feat_s4 + stem_residuals["4"]
    if fine_spatial_adapter is not None and decoder_fine_mix:
        feat_s4 = fine_spatial_adapter(feat_s4)
    feat_s2 = map_decoder[6](map_decoder[5](feat_s4))
    if stem_residuals is not None and "2" in stem_residuals:
        feat_s2 = feat_s2 + stem_residuals["2"]
    mask_logits = map_decoder[7](feat_s2)
    return mask_logits, {"8": feat_s8, "4": feat_s4, "2": feat_s2}


class AsymmetricRoadDecoderHead(nn.Module):
    """Dedicated road-only high-res residual refinement head isolated from keypoint gradients.

    Preserves clean keypoint detection on the shared `map_decoder` while allowing
    `HighResStemSkip`, mid-ViT residuals, Dice, and Soft-clDice to refine ONLY the
    road mask channel and stride-4 fine features without blurring sparse keypoints.
    """

    def __init__(self, mid_dim=256, detach_base=True, zero_init=True):
        super().__init__()
        self.detach_base = bool(detach_base)
        self.mid_proj_s4 = nn.Conv2d(mid_dim, 64, kernel_size=1, bias=False)
        self.s4_refine = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(64),
            nn.GELU(),
        )
        self.up_s4_to_s2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2, bias=False),
            LayerNorm2d(32),
            nn.GELU(),
        )
        self.s2_refine = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(32),
            nn.GELU(),
        )
        self.up_s2_to_s1 = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2, bias=False),
            nn.GELU(),
        )
        self.res_head = nn.Conv2d(16, 1, kernel_size=3, padding=1, bias=True)
        if zero_init:
            nn.init.zeros_(self.mid_proj_s4.weight)
            nn.init.zeros_(self.res_head.weight)
            nn.init.zeros_(self.res_head.bias)

    def forward(self, dec_s4, dec_s2, stem_residuals=None, mid_res=None):
        base_s4 = dec_s4.detach() if self.detach_base else dec_s4
        base_s2 = dec_s2.detach() if self.detach_base else dec_s2

        f4 = base_s4
        if stem_residuals is not None and "4" in stem_residuals:
            f4 = f4 + stem_residuals["4"]
        if mid_res is not None:
            mid_up = F.interpolate(
                mid_res.float(), size=f4.shape[-2:], mode="bilinear", align_corners=False
            ).to(f4.dtype)
            f4 = f4 + self.mid_proj_s4(mid_up)
        f4 = f4 + self.s4_refine(f4)

        f2 = base_s2 + self.up_s4_to_s2(f4)
        if stem_residuals is not None and "2" in stem_residuals:
            f2 = f2 + stem_residuals["2"]
        f2 = f2 + self.s2_refine(f2)

        road_residual = self.res_head(self.up_s2_to_s1(f2))
        return road_residual, f4


def _soft_erode(img):
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.minimum(p1, p2)


def _soft_dilate(img):
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def _soft_open(img):
    return _soft_dilate(_soft_erode(img))


def soft_skeletonize(img, iter_=3):
    """Differentiable morphological skeletonization in float32."""
    img = img.float()
    img1 = _soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(max(int(iter_) - 1, 0)):
        img = _soft_erode(img)
        img1 = _soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_dice_loss(logits, targets, smooth=1.0):
    """Float32 soft Dice loss over [B, C, H, W] logits and binary targets."""
    probs = torch.sigmoid(logits.float())
    tgt = targets.float()
    if tgt.sum() < 1e-3 and probs.sum() < 1e-3:
        return logits.new_zeros((), dtype=torch.float32)
    intersection = (probs * tgt).sum()
    denom = probs.sum() + tgt.sum()
    return 1.0 - (2.0 * intersection + smooth) / (denom + smooth)


def soft_cldice_loss(road_logits, road_targets, iter_=3, smooth=1.0):
    """Topology-preserving soft-clDice loss (Shit et al.) over [B, 1, H, W] road predictions."""
    probs = torch.sigmoid(road_logits.float())
    tgt = road_targets.float()
    if tgt.sum() < 1e-3:
        return road_logits.new_zeros((), dtype=torch.float32)
    skel_pred = soft_skeletonize(probs, iter_=iter_)
    skel_true = soft_skeletonize(tgt, iter_=iter_)
    tprec = ((skel_pred * tgt).sum() + smooth) / (skel_pred.sum() + smooth)
    tsens = ((skel_true * probs).sum() + smooth) / (skel_true.sum() + smooth)
    return 1.0 - (2.0 * tprec * tsens) / (tprec + tsens + 1e-6)


def apply_mask_gap_occlusion(mask_scores, prob=0.5, num_holes=3, min_size=8, max_size=14, road_focused=False):
    """Randomly attenuate small blocks on TopoNet mask_scores to prevent GT-corridor saturation."""
    if prob <= 0.0:
        return mask_scores
    b, _, h, w = mask_scores.shape
    keep = torch.ones((b, 1, h, w), device=mask_scores.device, dtype=mask_scores.dtype)
    for bi in range(b):
        if float(torch.rand((), device=mask_scores.device)) >= prob:
            continue
        road_coords = None
        if road_focused and mask_scores.shape[1] > 1:
            coords = torch.nonzero(mask_scores[bi, 1] > 0.30, as_tuple=False)
            if coords.numel() > 0:
                road_coords = coords
        for _ in range(int(num_holes)):
            hs = int(torch.randint(min_size, max_size + 1, (1,)).item())
            ws = int(torch.randint(min_size, max_size + 1, (1,)).item())
            if road_coords is not None:
                pick = int(torch.randint(0, road_coords.shape[0], (1,)).item())
                cy = int(road_coords[pick, 0].item())
                cx = int(road_coords[pick, 1].item())
                y0 = max(0, min(h - hs, cy - hs // 2))
                x0 = max(0, min(w - ws, cx - ws // 2))
            else:
                y0 = int(torch.randint(0, max(h - hs, 1), (1,)).item())
                x0 = int(torch.randint(0, max(w - ws, 1), (1,)).item())
            attenuation = float(torch.rand(()).item() * 0.15)
            keep[bi, 0, y0:y0 + hs, x0:x0 + ws] = attenuation
    return mask_scores * keep

