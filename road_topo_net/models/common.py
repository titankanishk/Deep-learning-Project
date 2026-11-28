"""Shared building blocks for multi-task road topology networks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    """Standard Conv2d -> BatchNorm2d -> ReLU block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class StripPoolingBlock(nn.Module):
    """Aggregates long-range horizontal/vertical road continuity via strip pooling."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        mid = max(channels // 2, 16)
        self.reduce = ConvBNReLU(channels, mid, kernel_size=1, padding=0)
        self.conv_h = nn.Conv2d(mid, mid, kernel_size=(1, 5), padding=(0, 2), bias=False)
        self.conv_v = nn.Conv2d(mid, mid, kernel_size=(5, 1), padding=(2, 0), bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        z = self.reduce(x)
        # Pool along width -> (B, mid, H, 1) and height -> (B, mid, 1, W)
        p_h = self.conv_h(F.adaptive_avg_pool2d(z, (h, 1)))
        p_v = self.conv_v(F.adaptive_avg_pool2d(z, (1, w)))
        strip = F.interpolate(p_h, size=(h, w), mode="bilinear", align_corners=False) + \
            F.interpolate(p_v, size=(h, w), mode="bilinear", align_corners=False)
        return F.relu(x + self.fuse(strip), inplace=True)


class MultiTaskDenseHeads(nn.Module):
    """Predicts road mask logits, junction/endpoint heatmap logits, and 2D orientation field."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.road_head = nn.Sequential(
            ConvBNReLU(in_channels, in_channels // 2),
            nn.Conv2d(in_channels // 2, 1, kernel_size=1),
        )
        self.keypoint_head = nn.Sequential(
            ConvBNReLU(in_channels, in_channels // 2),
            nn.Conv2d(in_channels // 2, 1, kernel_size=1),
        )
        self.orientation_head = nn.Sequential(
            ConvBNReLU(in_channels, in_channels // 2),
            nn.Conv2d(in_channels // 2, 2, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        road_logits = self.road_head(feat)
        keypoint_logits = self.keypoint_head(feat)
        raw_orient = self.orientation_head(feat)
        orientation_vec = F.normalize(raw_orient, p=2, dim=1, eps=1e-6)
        return {
            "road_logits": road_logits,
            "keypoint_logits": keypoint_logits,
            "orientation_vec": orientation_vec,
        }


def _sample_2d_points(
    tensor: torch.Tensor,
    coords_yx: torch.Tensor,
    image_hw: tuple[int, int],
) -> torch.Tensor:
    """Bilinearly samples `(B, C, Hf, Wf)` at pixel coordinates `coords_yx` `(B, N, 2)`."""
    h_img, w_img = image_hw
    y = coords_yx[..., 0]
    x = coords_yx[..., 1]
    norm_x = (x / max(w_img - 1, 1)) * 2.0 - 1.0
    norm_y = (y / max(h_img - 1, 1)) * 2.0 - 1.0
    grid = torch.stack([norm_x, norm_y], dim=-1).unsqueeze(2)  # (B, N, 1, 2)
    sampled = F.grid_sample(
        tensor, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return sampled.squeeze(3).transpose(1, 2)  # (B, N, C)


class OrientationTopoHead(nn.Module):
    """Scores candidate graph edges using curved tangent-guided corridor sampling.

    For each candidate pair (u, v):
      1. Extracts endpoint embeddings from `feat_map`.
      2. Forms a quadratic Bezier curve whose midpoint is steered by the predicted
         road orientation vectors at u and v.
      3. Samples `road_prob` and directional alignment `cos(2 * (theta_pred - phi_curve))`
         along the curve to classify edge connectivity.
    """

    def __init__(
        self,
        feat_dim: int,
        num_curve_samples: int = 16,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.num_curve_samples = num_curve_samples
        # Inputs: f_src + f_dst + (dy, dx, dist) + K*road_prob + K*orient_align
        in_dim = feat_dim * 2 + 3 + num_curve_samples * 2
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        t = torch.linspace(0.0, 1.0, num_curve_samples)
        self.register_buffer("curve_t", t, persistent=False)

    @staticmethod
    def _double_angle_to_unit_tangent(orient_vec: torch.Tensor) -> torch.Tensor:
        """Converts (cos 2theta, sin 2theta) -> unit tangent (sin_theta_y, cos_theta_x)."""
        theta = 0.5 * torch.atan2(orient_vec[..., 1], orient_vec[..., 0])
        return torch.stack([torch.sin(theta), torch.cos(theta)], dim=-1)

    def forward(
        self,
        feat_map: torch.Tensor,
        road_logits: torch.Tensor,
        orientation_vec: torch.Tensor,
        src_yx: torch.Tensor,
        dst_yx: torch.Tensor,
        image_hw: tuple[int, int],
    ) -> torch.Tensor:
        """
        Args:
            feat_map: `(B, C, Hf, Wf)` stride-4 backbone features.
            road_logits: `(B, 1, H, W)` dense road logits.
            orientation_vec: `(B, 2, H, W)` normalized `(cos 2theta, sin 2theta)`.
            src_yx: `(B, P, 2)` source coordinates in `(y, x)` pixel space.
            dst_yx: `(B, P, 2)` destination coordinates in `(y, x)` pixel space.
            image_hw: `(H, W)` pixel dimensions.

        Returns:
            `edge_logits`: `(B, P)` raw logits for each candidate pair.
        """
        bsz, n_pairs, _ = src_yx.shape
        h_img, w_img = image_hw
        scale = float(max(h_img, w_img, 1))

        f_src = _sample_2d_points(feat_map, src_yx, image_hw)
        f_dst = _sample_2d_points(feat_map, dst_yx, image_hw)

        # Resolve pi-periodic road tangent at endpoints along chord direction
        o_src = _sample_2d_points(orientation_vec, src_yx, image_hw)
        t_src = self._double_angle_to_unit_tangent(o_src)
        chord = dst_yx - src_yx
        chord_len = torch.linalg.norm(chord, dim=-1, keepdim=True).clamp_min(1e-4)
        chord_unit = chord / chord_len
        sign = torch.where((t_src * chord_unit).sum(dim=-1, keepdim=True) >= 0, 1.0, -1.0)
        t_src = t_src * sign

        # Quadratic Bezier control point offset by 25% of chord along endpoint tangent
        mid = 0.5 * (src_yx + dst_yx)
        ctrl = mid + 0.25 * chord_len * (t_src - chord_unit)

        t = self.curve_t.view(1, 1, self.num_curve_samples, 1)  # (1, 1, K, 1)
        p0 = src_yx.unsqueeze(2)
        p1 = ctrl.unsqueeze(2)
        p2 = dst_yx.unsqueeze(2)

        curve_yx = ((1.0 - t) ** 2) * p0 + 2.0 * (1.0 - t) * t * p1 + (t ** 2) * p2
        curve_yx_flat = curve_yx.reshape(bsz, n_pairs * self.num_curve_samples, 2)

        # Tangent vector of quadratic Bezier: dB/dt = 2(1-t)(p1-p0) + 2t(p2-p1)
        d_curve = 2.0 * (1.0 - t) * (p1 - p0) + 2.0 * t * (p2 - p1)
        phi = torch.atan2(d_curve[..., 0], d_curve[..., 1])  # atan2(dy, dx)
        curve_double = torch.stack([torch.cos(2.0 * phi), torch.sin(2.0 * phi)], dim=-1)

        road_prob = torch.sigmoid(road_logits)
        sampled_prob = _sample_2d_points(road_prob, curve_yx_flat, image_hw).reshape(
            bsz, n_pairs, self.num_curve_samples
        )
        sampled_orient = _sample_2d_points(orientation_vec, curve_yx_flat, image_hw).reshape(
            bsz, n_pairs, self.num_curve_samples, 2
        )
        # Alignment cos(2 * (theta - phi)) in [-1, 1]
        orient_align = (sampled_orient * curve_double).sum(dim=-1)

        rel_geom = torch.cat([chord / scale, chord_len / scale], dim=-1)
        pair_feat = torch.cat(
            [f_src, f_dst, rel_geom, sampled_prob, orient_align], dim=-1
        )
        return self.edge_mlp(pair_feat).squeeze(-1)
