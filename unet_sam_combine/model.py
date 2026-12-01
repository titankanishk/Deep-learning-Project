"""
model.py
========
Unified SAM 2 + UNet+++ + SAM-Road (TopoNet) Architecture:
  1. Encoder: SAM 2 Hierarchical Vision Transformer (Hiera) with injected Bottleneck Adapters.
  2. Decoder: UNet+++ Full-Scale Skip Connections fusing strides 4, 8, 16, 32 with deep supervision.
  3. Dual Dense Heads: Road Segmentation Logits + Spline Control-Point Gaussian Heatmap Logits.
  4. SAM-Road Topology Head (TopoNetHead): Local peak NMS, high-res grid sampling, and pairwise Edge MLP.
"""

import math
import os.path as osp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────────
# 1. SAM 2 Hiera Encoder with Bottleneck Adapters
# ──────────────────────────────────────────────────────────────────────────────

class HieraAdapter(nn.Module):
    """
    Residual bottleneck adapter injected into Hiera Transformer blocks.
    Zero-initialized output projection ensures identity behavior at initialization.
    """
    def __init__(self, embed_dim, bottleneck_dim=64, scale=0.5):
        super().__init__()
        self.scale = scale
        self.down = nn.Linear(embed_dim, bottleneck_dim, bias=False)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck_dim, embed_dim, bias=False)

        # Initialize down projection with Kaiming, and up projection with zeros
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x + self.scale * self.up(self.act(self.down(x)))


class HieraBlock(nn.Module):
    """
    Windowed multi-head self-attention with F.scaled_dot_product_attention
    + MLP block with injected Bottleneck Adapter.
    Uses windowed attention matching SAM 2 / Hiera architecture for efficient
    high-resolution 1024x1024 processing.
    """
    def __init__(self, dim, num_heads, mlp_ratio=4.0, bottleneck_dim=64, window_size=16):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        self.adapter = HieraAdapter(dim, bottleneck_dim=bottleneck_dim)

    def forward(self, x):
        # x: (B, H, W, C)
        B, H, W, C = x.shape
        shortcut = x

        normed = self.norm1(x)
        ws = min(self.window_size, H, W)

        # Pad if H or W not divisible by window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            normed = F.pad(normed, (0, 0, 0, pad_w, 0, pad_h))
            H_pad, W_pad = H + pad_h, W + pad_w
        else:
            H_pad, W_pad = H, W

        # Window partition: (B, H_pad // ws, ws, W_pad // ws, ws, C) -> (num_windows, ws * ws, C)
        num_win_h = H_pad // ws
        num_win_w = W_pad // ws
        x_win = normed.view(B, num_win_h, ws, num_win_w, ws, C)
        windows = x_win.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, C)

        # QKV projection
        qkv = self.qkv(windows).reshape(-1, ws * ws, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (num_win, num_heads, ws*ws, head_dim)

        # Efficient scaled dot product attention (FlashAttention / memory efficient)
        out_win = F.scaled_dot_product_attention(q, k, v)
        out_win = out_win.transpose(1, 2).reshape(-1, ws * ws, C)
        out_win = self.proj(out_win)

        # Reverse window partition
        out = out_win.view(B, num_win_h, num_win_w, ws, ws, C).permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H_pad, W_pad, C)
        if pad_h > 0 or pad_w > 0:
            out = out[:, :H, :W, :].contiguous()

        x = shortcut + out
        x = x + self.mlp(self.norm2(x))
        # Adapter residual
        x = self.adapter(x)
        return x


class SAM2HieraEncoder(nn.Module):
    """
    Hierarchical vision transformer (Hiera) extracting 4 multi-scale feature maps
    at strides 4, 8, 16, and 32 for an input of shape (B, 3, 1024, 1024).
    """
    def __init__(
        self,
        in_chans=3,
        embed_dims=[96, 192, 384, 768],
        depths=[1, 2, 8, 2],
        num_heads=[1, 2, 4, 8],
        adapter_bottleneck=64,
    ):
        super().__init__()
        self.embed_dims = embed_dims

        # Initial patch embedding: stride 4 -> 256x256
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_chans, embed_dims[0] // 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dims[0] // 2),
            nn.GELU(),
            nn.Conv2d(embed_dims[0] // 2, embed_dims[0], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(embed_dims[0]),
        )

        # Stage 0: Stride 4 (256x256)
        self.stage0 = nn.ModuleList([
            HieraBlock(embed_dims[0], num_heads[0], bottleneck_dim=adapter_bottleneck)
            for _ in range(depths[0])
        ])

        # Downsample to Stride 8 (128x128)
        self.down1 = nn.Sequential(
            nn.Conv2d(embed_dims[0], embed_dims[1], kernel_size=2, stride=2),
            nn.BatchNorm2d(embed_dims[1]),
        )
        # Stage 1: Stride 8
        self.stage1 = nn.ModuleList([
            HieraBlock(embed_dims[1], num_heads[1], bottleneck_dim=adapter_bottleneck)
            for _ in range(depths[1])
        ])

        # Downsample to Stride 16 (64x64)
        self.down2 = nn.Sequential(
            nn.Conv2d(embed_dims[1], embed_dims[2], kernel_size=2, stride=2),
            nn.BatchNorm2d(embed_dims[2]),
        )
        # Stage 2: Stride 16
        self.stage2 = nn.ModuleList([
            HieraBlock(embed_dims[2], num_heads[2], bottleneck_dim=adapter_bottleneck)
            for _ in range(depths[2])
        ])

        # Downsample to Stride 32 (32x32)
        self.down3 = nn.Sequential(
            nn.Conv2d(embed_dims[2], embed_dims[3], kernel_size=2, stride=2),
            nn.BatchNorm2d(embed_dims[3]),
        )
        # Stage 3: Stride 32
        self.stage3 = nn.ModuleList([
            HieraBlock(embed_dims[3], num_heads[3], bottleneck_dim=adapter_bottleneck)
            for _ in range(depths[3])
        ])

    def forward(self, x):
        # x: (B, 3, 1024, 1024)
        # Patch embed -> (B, 96, 256, 256)
        feat0 = self.patch_embed(x)
        feat0_b = feat0.permute(0, 2, 3, 1).contiguous()
        for blk in self.stage0:
            feat0_b = blk(feat0_b)
        s4 = feat0_b.permute(0, 3, 1, 2).contiguous()  # (B, 96, 256, 256)

        # Stage 1 -> Stride 8 (128x128)
        feat1 = self.down1(s4)
        feat1_b = feat1.permute(0, 2, 3, 1).contiguous()
        for blk in self.stage1:
            feat1_b = blk(feat1_b)
        s8 = feat1_b.permute(0, 3, 1, 2).contiguous()  # (B, 192, 128, 128)

        # Stage 2 -> Stride 16 (64x64)
        feat2 = self.down2(s8)
        feat2_b = feat2.permute(0, 2, 3, 1).contiguous()
        for blk in self.stage2:
            feat2_b = blk(feat2_b)
        s16 = feat2_b.permute(0, 3, 1, 2).contiguous() # (B, 384, 64, 64)

        # Stage 3 -> Stride 32 (32x32)
        feat3 = self.down3(s16)
        feat3_b = feat3.permute(0, 2, 3, 1).contiguous()
        for blk in self.stage3:
            feat3_b = blk(feat3_b)
        s32 = feat3_b.permute(0, 3, 1, 2).contiguous() # (B, 768, 32, 32)

        return [s4, s8, s16, s32]

    def freeze_backbone_weights(self):
        """Freezes Hiera backbone weights while keeping adapters trainable."""
        for name, param in self.named_parameters():
            if "adapter" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False


# ──────────────────────────────────────────────────────────────────────────────
# 2. UNet+++ Full-Scale Skip Connection Decoder
# ──────────────────────────────────────────────────────────────────────────────

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet3PlusDecoder(nn.Module):
    """
    UNet+++ decoder aggregating multi-scale features from 4 encoder strides (s4, s8, s16, s32)
    with skip_ch=64, followed by deep supervision and progressive refinement back to 1024x1024.
    """
    def __init__(self, enc_channels=[96, 192, 384, 768], skip_ch=64):
        super().__init__()
        self.skip_ch = skip_ch
        total_cat_ch = skip_ch * 4  # 256

        # Encoders to decoder projections:
        # Level 4 (Stride 32, 32x32)
        self.s4_to_d4 = nn.Sequential(nn.MaxPool2d(8, 8), ConvBNReLU(enc_channels[0], skip_ch))
        self.s8_to_d4 = nn.Sequential(nn.MaxPool2d(4, 4), ConvBNReLU(enc_channels[1], skip_ch))
        self.s16_to_d4 = nn.Sequential(nn.MaxPool2d(2, 2), ConvBNReLU(enc_channels[2], skip_ch))
        self.s32_to_d4 = ConvBNReLU(enc_channels[3], skip_ch)
        self.fuse_d4 = ConvBNReLU(total_cat_ch, total_cat_ch)

        # Level 3 (Stride 16, 64x64)
        self.s4_to_d3 = nn.Sequential(nn.MaxPool2d(4, 4), ConvBNReLU(enc_channels[0], skip_ch))
        self.s8_to_d3 = nn.Sequential(nn.MaxPool2d(2, 2), ConvBNReLU(enc_channels[1], skip_ch))
        self.s16_to_d3 = ConvBNReLU(enc_channels[2], skip_ch)
        self.d4_to_d3 = ConvBNReLU(total_cat_ch, skip_ch)
        self.fuse_d3 = ConvBNReLU(total_cat_ch, total_cat_ch)

        # Level 2 (Stride 8, 128x128)
        self.s4_to_d2 = nn.Sequential(nn.MaxPool2d(2, 2), ConvBNReLU(enc_channels[0], skip_ch))
        self.s8_to_d2 = ConvBNReLU(enc_channels[1], skip_ch)
        self.d3_to_d2 = ConvBNReLU(total_cat_ch, skip_ch)
        self.d4_to_d2 = ConvBNReLU(total_cat_ch, skip_ch)
        self.fuse_d2 = ConvBNReLU(total_cat_ch, total_cat_ch)

        # Level 1 (Stride 4, 256x256)
        self.s4_to_d1 = ConvBNReLU(enc_channels[0], skip_ch)
        self.d2_to_d1 = ConvBNReLU(total_cat_ch, skip_ch)
        self.d3_to_d1 = ConvBNReLU(total_cat_ch, skip_ch)
        self.d4_to_d1 = ConvBNReLU(total_cat_ch, skip_ch)
        self.fuse_d1 = ConvBNReLU(total_cat_ch, total_cat_ch)

        # Progressive 4x Refinement from 256x256 to 1024x1024 (64 channels)
        self.refine_upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),  # 256 -> 512
            ConvBNReLU(total_cat_ch, 128),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),  # 512 -> 1024
            ConvBNReLU(128, skip_ch),
        )

        # Deep supervision projection heads
        self.aux_d4 = nn.Conv2d(total_cat_ch, 1, kernel_size=1)
        self.aux_d3 = nn.Conv2d(total_cat_ch, 1, kernel_size=1)
        self.aux_d2 = nn.Conv2d(total_cat_ch, 1, kernel_size=1)

    def forward(self, enc_feats):
        s4, s8, s16, s32 = enc_feats

        # d4 (32x32)
        d4 = self.fuse_d4(torch.cat([
            self.s4_to_d4(s4),
            self.s8_to_d4(s8),
            self.s16_to_d4(s16),
            self.s32_to_d4(s32),
        ], dim=1))

        # d3 (64x64)
        up_d4_to_d3 = F.interpolate(self.d4_to_d3(d4), size=s16.shape[2:], mode="bilinear", align_corners=True)
        d3 = self.fuse_d3(torch.cat([
            self.s4_to_d3(s4),
            self.s8_to_d3(s8),
            self.s16_to_d3(s16),
            up_d4_to_d3,
        ], dim=1))

        # d2 (128x128)
        up_d4_to_d2 = F.interpolate(self.d4_to_d2(d4), size=s8.shape[2:], mode="bilinear", align_corners=True)
        up_d3_to_d2 = F.interpolate(self.d3_to_d2(d3), size=s8.shape[2:], mode="bilinear", align_corners=True)
        d2 = self.fuse_d2(torch.cat([
            self.s4_to_d2(s4),
            self.s8_to_d2(s8),
            up_d3_to_d2,
            up_d4_to_d2,
        ], dim=1))

        # d1 (256x256)
        up_d4_to_d1 = F.interpolate(self.d4_to_d1(d4), size=s4.shape[2:], mode="bilinear", align_corners=True)
        up_d3_to_d1 = F.interpolate(self.d3_to_d1(d3), size=s4.shape[2:], mode="bilinear", align_corners=True)
        up_d2_to_d1 = F.interpolate(self.d2_to_d1(d2), size=s4.shape[2:], mode="bilinear", align_corners=True)
        d1 = self.fuse_d1(torch.cat([
            self.s4_to_d1(s4),
            up_d2_to_d1,
            up_d3_to_d1,
            up_d4_to_d1,
        ], dim=1))

        # 1024x1024 High-Resolution Feature Map (64 channels)
        feat_1024 = self.refine_upsample(d1)

        aux_outputs = {
            "aux_d4": self.aux_d4(d4),
            "aux_d3": self.aux_d3(d3),
            "aux_d2": self.aux_d2(d2),
        }
        return feat_1024, aux_outputs


# ──────────────────────────────────────────────────────────────────────────────
# 3. SAM-Road Topology Head (TopoNetHead)
# ──────────────────────────────────────────────────────────────────────────────

class TopoNetHead(nn.Module):
    """
    Topology Head for Road Graph Edge Connectivity Prediction.
    Samples local high-res features for candidate vertices via F.grid_sample,
    concatenates normalized coordinates, and predicts edge logits for pairs within radius R.
    """
    def __init__(self, in_features=64, node_dim=128, max_radius=80.0, top_k=512):
        super().__init__()
        self.max_radius = max_radius
        # Bound NMS candidates before callers construct radius-neighbour pairs.
        self.top_k = top_k

        # Node feature projection: [sampled_feat(64) + normalized_xy(2)] -> node_dim
        self.node_mlp = nn.Sequential(
            nn.Linear(in_features + 2, node_dim),
            nn.LayerNorm(node_dim),
            nn.ReLU(inplace=True),
            nn.Linear(node_dim, node_dim),
            nn.LayerNorm(node_dim),
        )

        # Edge feature projection: [node_i(128) + node_j(128) + dx/R + dy/R + dist/R] -> 1
        edge_in_dim = node_dim * 2 + 3
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in_dim, node_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(node_dim, node_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(node_dim // 2, 1),
        )

    def extract_control_points_nms(self, heatmap, threshold=0.3, min_dist=8, max_points=None):
        """
        Extracts peak control-point coordinates (x, y) from a single 2D heatmap tensor (H, W).
        """
        # Local max pool with kernel size = 2 * min_dist + 1
        kernel_size = 2 * min_dist + 1
        pad = min_dist
        h_pool = F.max_pool2d(heatmap.unsqueeze(0).unsqueeze(0), kernel_size=kernel_size, stride=1, padding=pad).squeeze()
        peaks = (heatmap == h_pool) & (heatmap >= threshold)

        y_coords, x_coords = torch.nonzero(peaks, as_tuple=True)
        if len(x_coords) == 0:
            return torch.zeros((0, 2), dtype=torch.float32, device=heatmap.device)

        scores = heatmap[y_coords, x_coords]
        # Sort by confidence score descending
        max_points = self.top_k if max_points is None else min(max_points, self.top_k)
        order = torch.argsort(scores, descending=True)[:max_points]
        pts_x = x_coords[order].float()
        pts_y = y_coords[order].float()
        return torch.stack([pts_x, pts_y], dim=-1)

    def sample_node_features(self, feat_map, vertices_xy, height=1024, width=1024):
        """
        Extracts local features for vertex coordinates via bilinear grid_sample.
        Args:
            feat_map: (C, H, W)
            vertices_xy: (N, 2) in pixels [0, width) x [0, height)
        Returns:
            node_embeddings: (N, node_dim)
        """
        N = len(vertices_xy)
        if N == 0:
            device = feat_map.device
            return torch.zeros((0, self.node_mlp[-1].normalized_shape[0]), device=device)

        # Normalize (x, y) to grid coordinates in [-1, 1]
        norm_x = (vertices_xy[:, 0] / (width - 1.0)) * 2.0 - 1.0
        norm_y = (vertices_xy[:, 1] / (height - 1.0)) * 2.0 - 1.0
        grid = torch.stack([norm_x, norm_y], dim=-1).view(1, 1, N, 2)

        # Sample features: (1, C, 1, N) -> (C, N) -> (N, C)
        sampled = F.grid_sample(
            feat_map.unsqueeze(0),
            grid,
            mode="bilinear",
            align_corners=True,
        ).squeeze(0).squeeze(1).permute(1, 0)

        # Concatenate normalized coordinate features
        coords_norm = torch.stack([norm_x, norm_y], dim=-1)
        node_input = torch.cat([sampled, coords_norm], dim=-1)
        return self.node_mlp(node_input)

    def forward_pairs(self, node_feats, vertices_xy, candidate_pairs):
        """
        Predicts edge connection logits for given candidate vertex pairs.
        Args:
            node_feats: (N, node_dim)
            vertices_xy: (N, 2)
            candidate_pairs: (P, 2)
        Returns:
            edge_logits: (P,)
        """
        if len(candidate_pairs) == 0:
            return torch.zeros((0,), device=node_feats.device)

        u = candidate_pairs[:, 0]
        v = candidate_pairs[:, 1]

        h_u = node_feats[u]
        h_v = node_feats[v]

        pos_u = vertices_xy[u]
        pos_v = vertices_xy[v]

        diff = pos_v - pos_u
        dx = (diff[:, 0] / self.max_radius).unsqueeze(-1)
        dy = (diff[:, 1] / self.max_radius).unsqueeze(-1)
        dist = (torch.norm(diff, dim=-1) / self.max_radius).unsqueeze(-1)

        edge_input = torch.cat([h_u, h_v, dx, dy, dist], dim=-1)
        return self.edge_mlp(edge_input).squeeze(-1)


# ──────────────────────────────────────────────────────────────────────────────
# 4. Complete Unified Model: SAM2UNet3PlusRoadGraph
# ──────────────────────────────────────────────────────────────────────────────

class SAM2UNet3PlusRoadGraph(nn.Module):
    """
    Unified Architecture combining:
      - SAM 2 (Hiera) with bottleneck adapters (Strides 4, 8, 16, 32)
      - UNet+++ Full-scale skip connections with 4x refinement up to 1024x1024
      - Dual Dense Prediction Heads: Segmentation + Keypoint Gaussian Heatmap
      - TopoNetHead: candidate graph extraction and pairwise edge prediction
    """
    def __init__(
        self,
        hiera_embed_dims=[96, 192, 384, 768],
        hiera_depths=[1, 2, 8, 2],
        hiera_num_heads=[1, 2, 4, 8],
        adapter_bottleneck=64,
        skip_ch=64,
        topo_max_radius=80.0,
        topo_top_k=512,
    ):
        super().__init__()
        # 1. Encoder
        self.encoder = SAM2HieraEncoder(
            in_chans=3,
            embed_dims=hiera_embed_dims,
            depths=hiera_depths,
            num_heads=hiera_num_heads,
            adapter_bottleneck=adapter_bottleneck,
        )

        # 2. Decoder
        self.decoder = UNet3PlusDecoder(
            enc_channels=hiera_embed_dims,
            skip_ch=skip_ch,
        )

        # 3. Dense Heads (on top of 1024x1024 x 64 feature map)
        self.seg_head = nn.Conv2d(skip_ch, 1, kernel_size=1)
        self.keypoint_head = nn.Conv2d(skip_ch, 1, kernel_size=1)

        # 4. Topology Head
        self.topo_head = TopoNetHead(
            in_features=skip_ch,
            node_dim=128,
            max_radius=topo_max_radius,
            top_k=topo_top_k,
        )

    def freeze_encoder_backbone(self):
        """Freezes encoder backbone parameters, keeping adapters and decoder trainable."""
        self.encoder.freeze_backbone_weights()

    def load_sam2_weights(self, checkpoint_path):
        """
        Loads official SAM 2 checkpoint weights into the Hiera backbone if available.
        """
        if not osp.exists(checkpoint_path):
            print(f"[SAM2UNet3PlusRoadGraph] Warning: Checkpoint {checkpoint_path} not found. Using initialized weights.")
            return False

        print(f"[SAM2UNet3PlusRoadGraph] Loading SAM 2 pretrained weights from {checkpoint_path}...")
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))

        # Map SAM 2 keys if needed
        model_dict = self.encoder.state_dict()
        matched_dict = {}
        for k, v in state_dict.items():
            clean_k = k.replace("image_encoder.trunk.", "").replace("image_encoder.", "")
            if clean_k in model_dict and model_dict[clean_k].shape == v.shape:
                matched_dict[clean_k] = v

        model_dict.update(matched_dict)
        self.encoder.load_state_dict(model_dict, strict=False)
        print(f"[SAM2UNet3PlusRoadGraph] Loaded {len(matched_dict)} matching layers from SAM 2 checkpoint.")
        return True

    def forward_dense(self, x):
        """
        Forward pass through Encoder + UNet+++ Decoder + Dual Dense Heads.
        """
        enc_feats = self.encoder(x)
        feat_1024, aux_outputs = self.decoder(enc_feats)

        seg_logits = self.seg_head(feat_1024)
        keypoint_logits = self.keypoint_head(feat_1024)

        return {
            "seg_logits": seg_logits,
            "keypoint_logits": keypoint_logits,
            "feat_1024": feat_1024,
            "aux_d4": aux_outputs["aux_d4"],
            "aux_d3": aux_outputs["aux_d3"],
            "aux_d2": aux_outputs["aux_d2"],
        }

    def forward(self, x, vertices_list=None, candidate_pairs_list=None, max_pairs_per_tile=512):
        """
        Full forward pass.
        If vertices_list and candidate_pairs_list are provided, computes edge logits (Phase 2 training).
        Otherwise returns dense maps and candidate graph predictions (Inference / Phase 1).
        """
        dense_out = self.forward_dense(x)
        seg_logits = dense_out["seg_logits"]
        keypoint_logits = dense_out["keypoint_logits"]
        feat_1024 = dense_out["feat_1024"]

        edge_logits_list = []
        selected_pairs_idx_list = []
        if vertices_list is not None and candidate_pairs_list is not None:
            # Training Mode (Phase 2): evaluate topology loss on candidate pairs
            B = x.shape[0]
            for b in range(B):
                verts = vertices_list[b]
                pairs = candidate_pairs_list[b]
                if len(verts) == 0 or len(pairs) == 0:
                    edge_logits_list.append(torch.zeros((0,), device=x.device))
                    selected_pairs_idx_list.append(torch.zeros((0,), dtype=torch.long, device=x.device))
                    continue

                if self.training and max_pairs_per_tile > 0 and len(pairs) > max_pairs_per_tile:
                    # Random subsample to keep memory lightweight on 6GB VRAM
                    perm = torch.randperm(len(pairs), device=pairs.device)[:max_pairs_per_tile]
                    sampled_pairs = pairs[perm]
                    selected_pairs_idx_list.append(perm)
                else:
                    sampled_pairs = pairs
                    selected_pairs_idx_list.append(torch.arange(len(pairs), device=pairs.device))

                node_feats = self.topo_head.sample_node_features(feat_1024[b], verts)
                e_logits = self.topo_head.forward_pairs(node_feats, verts, sampled_pairs)
                edge_logits_list.append(e_logits)

        dense_out["edge_logits_list"] = edge_logits_list
        dense_out["selected_pairs_idx_list"] = selected_pairs_idx_list
        return dense_out


def build_sam2_unet3plus_model(
    checkpoint_sam2=None,
    freeze_backbone=True,
    model_cfg="tiny",
    topo_top_k=512,
):
    """
    Builder function for the complete SAM 2 + UNet+++ + TopoNet road graph model.
    """
    # Hiera-Tiny is the laptop-friendly default.  Small keeps the same feature
    # widths but uses the deeper third stage from the SAM 2 configuration.
    if model_cfg not in {"tiny", "small"}:
        raise ValueError(f"Unsupported model_cfg={model_cfg!r}; expected 'tiny' or 'small'.")
    stage2_depth = 7 if model_cfg == "tiny" else 11
    model = SAM2UNet3PlusRoadGraph(
        hiera_embed_dims=[96, 192, 384, 768],
        hiera_depths=[1, 2, stage2_depth, 2],
        hiera_num_heads=[1, 2, 4, 8],
        adapter_bottleneck=64,
        skip_ch=64,
        topo_max_radius=80.0,
        topo_top_k=topo_top_k,
    )
    if checkpoint_sam2 and osp.exists(checkpoint_sam2):
        model.load_sam2_weights(checkpoint_sam2)
    if freeze_backbone:
        model.freeze_encoder_backbone()
    return model
