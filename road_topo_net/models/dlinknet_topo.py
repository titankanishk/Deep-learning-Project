"""DLinkNet34-MultiTask: Dilated ResNet-34 encoder-decoder with orientation & topology heads."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights

from road_topo_net.models.common import (
    ConvBNReLU,
    MultiTaskDenseHeads,
    OrientationTopoHead,
)


class DilatedCenterBlock(nn.Module):
    """Multi-scale dilated convolution bottleneck from D-LinkNet (dilations 1, 2, 4, 8)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.d1 = nn.Conv2d(channels, channels, 3, padding=1, dilation=1, bias=False)
        self.d2 = nn.Conv2d(channels, channels, 3, padding=2, dilation=2, bias=False)
        self.d4 = nn.Conv2d(channels, channels, 3, padding=4, dilation=4, bias=False)
        self.d8 = nn.Conv2d(channels, channels, 3, padding=8, dilation=8, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = F.relu(self.d1(x), inplace=True)
        b2 = F.relu(self.d2(b1), inplace=True)
        b3 = F.relu(self.d4(b2), inplace=True)
        b4 = F.relu(self.d8(b3), inplace=True)
        return self.act(self.bn(x + b1 + b2 + b3 + b4))


class DecoderStage(nn.Module):
    """Upsampling decoder block that fuses a skip feature map."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.reduce = ConvBNReLU(in_channels, out_channels, kernel_size=1, padding=0)
        self.fuse = nn.Sequential(
            ConvBNReLU(out_channels + skip_channels, out_channels, kernel_size=3, padding=1),
            ConvBNReLU(out_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = self.reduce(x)
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.fuse(x)


class DLinkNet34MultiTask(nn.Module):
    """ResNet-34 + D-LinkNet dilated center + multi-task road/keypoint/orientation/topo heads."""

    def __init__(
        self,
        pretrained_backbone: bool = False,
        use_topo_head: bool = True,
        num_curve_samples: int = 16,
    ) -> None:
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained_backbone else None
        backbone = resnet34(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # stride 2, 64
        self.pool = backbone.maxpool  # stride 4
        self.enc1 = backbone.layer1   # stride 4, 64
        self.enc2 = backbone.layer2   # stride 8, 128
        self.enc3 = backbone.layer3   # stride 16, 256
        self.enc4 = backbone.layer4   # stride 32, 512

        self.center = DilatedCenterBlock(512)

        self.dec4 = DecoderStage(512, 256, 256)
        self.dec3 = DecoderStage(256, 128, 128)
        self.dec2 = DecoderStage(128, 64, 64)   # stride 4, 64
        self.dec1 = DecoderStage(64, 64, 64)    # stride 2, 64
        self.final_conv = ConvBNReLU(64, 32, kernel_size=3, padding=1)

        self.dense_heads = MultiTaskDenseHeads(32)
        self.use_topo_head = use_topo_head
        self.topo_head = (
            OrientationTopoHead(feat_dim=64, num_curve_samples=num_curve_samples)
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

        s0 = self.stem(images)           # (B, 64, H/2, W/2)
        s1 = self.enc1(self.pool(s0))    # (B, 64, H/4, W/4)
        s2 = self.enc2(s1)               # (B, 128, H/8, W/8)
        s3 = self.enc3(s2)               # (B, 256, H/16, W/16)
        s4 = self.center(self.enc4(s3))  # (B, 512, H/32, W/32)

        d4 = self.dec4(s4, s3)           # H/16
        d3 = self.dec3(d4, s2)           # H/8
        d2 = self.dec2(d3, s1)           # H/4 (topo feature map)
        d1 = self.dec1(d2, s0)           # H/2
        up = F.interpolate(d1, size=(h, w), mode="bilinear", align_corners=False)
        dense_feat = self.final_conv(up)

        outputs = self.dense_heads(dense_feat)
        outputs["topo_feat"] = d2

        if self.topo_head is not None and src_yx is not None and dst_yx is not None:
            outputs["edge_logits"] = self.topo_head(
                d2,
                outputs["road_logits"],
                outputs["orientation_vec"],
                src_yx,
                dst_yx,
                (h, w),
            )
        return outputs
