"""ConvNeXtFPNTopo: Hierarchical ConvNeXt-Tiny + Strip-Pooling FPN + OrientationTopoHead."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

from road_topo_net.models.common import (
    ConvBNReLU,
    MultiTaskDenseHeads,
    OrientationTopoHead,
    StripPoolingBlock,
)


class ConvNeXtFPNTopo(nn.Module):
    """ConvNeXt-Tiny hierarchical FPN with strip pooling and orientation-guided edge scoring."""

    # Stage indices inside torchvision.models.convnext_tiny().features
    _STAGE_CHANNELS = (96, 192, 384, 768)

    def __init__(
        self,
        pretrained_backbone: bool = False,
        fpn_dim: int = 128,
        use_topo_head: bool = True,
        num_curve_samples: int = 16,
    ) -> None:
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained_backbone else None
        features = convnext_tiny(weights=weights).features

        self.stage1 = nn.Sequential(features[0], features[1])  # stride 4, 96
        self.stage2 = nn.Sequential(features[2], features[3])  # stride 8, 192
        self.stage3 = nn.Sequential(features[4], features[5])  # stride 16, 384
        self.stage4 = nn.Sequential(features[6], features[7])  # stride 32, 768

        self.lat4 = nn.Conv2d(self._STAGE_CHANNELS[3], fpn_dim, kernel_size=1)
        self.lat3 = nn.Conv2d(self._STAGE_CHANNELS[2], fpn_dim, kernel_size=1)
        self.lat2 = nn.Conv2d(self._STAGE_CHANNELS[1], fpn_dim, kernel_size=1)
        self.lat1 = nn.Conv2d(self._STAGE_CHANNELS[0], fpn_dim, kernel_size=1)

        self.smooth4 = ConvBNReLU(fpn_dim, fpn_dim)
        self.smooth3 = ConvBNReLU(fpn_dim, fpn_dim)
        self.smooth2 = StripPoolingBlock(fpn_dim)
        self.smooth1 = StripPoolingBlock(fpn_dim)

        self.fuse_head = nn.Sequential(
            ConvBNReLU(fpn_dim * 2, fpn_dim),
            ConvBNReLU(fpn_dim, fpn_dim // 2),
        )
        self.dense_heads = MultiTaskDenseHeads(fpn_dim // 2)

        self.use_topo_head = use_topo_head
        self.topo_head = (
            OrientationTopoHead(feat_dim=fpn_dim, num_curve_samples=num_curve_samples)
            if use_topo_head
            else None
        )

    def forward(
        self,
        images: torch.Tensor,
        src_yx: torch.Tensor | None = None,
        dst_yx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        _, _, h, w = images.shape

        c1 = self.stage1(images)  # H/4
        c2 = self.stage2(c1)      # H/8
        c3 = self.stage3(c2)      # H/16
        c4 = self.stage4(c3)      # H/32

        p4 = self.smooth4(self.lat4(c4))
        p3 = self.smooth3(
            self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.smooth2(
            self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        )
        p1 = self.smooth1(
            self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        )

        # Combine stride-4 and stride-8 features at full resolution for crisp narrow roads
        p2_up = F.interpolate(p2, size=p1.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.fuse_head(torch.cat([p1, p2_up], dim=1))
        full_feat = F.interpolate(fused, size=(h, w), mode="bilinear", align_corners=False)

        outputs = self.dense_heads(full_feat)
        outputs["topo_feat"] = p1

        if self.topo_head is not None and src_yx is not None and dst_yx is not None:
            outputs["edge_logits"] = self.topo_head(
                p1,
                outputs["road_logits"],
                outputs["orientation_vec"],
                src_yx,
                dst_yx,
                (h, w),
            )
        return outputs
