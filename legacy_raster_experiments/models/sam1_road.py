import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything import sam_model_registry

class SAM1RoadDecoder(nn.Module):
    """
    Progressive 16x upsampling decoder for SAM 1 ViT-B (from 64x64 feature map to 1024x1024 mask).
    Uses residual-style Conv blocks and progressive bilinear upsampling.
    """
    def __init__(self, in_channels=256):
        super().__init__()
        # Stage 1: 64x64 -> 128x128
        self.up1 = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )

        # Stage 2: 128x128 -> 256x256
        self.up2 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )

        # Stage 3: 256x256 -> 512x512
        self.up3 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )

        # Stage 4: 512x512 -> 1024x1024
        self.up4 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )

        # Final projection to 1-channel road logits
        self.final_head = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1)
        )

    def forward(self, feat):
        x = self.up1(feat)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        logits = self.final_head(x)
        return logits

class SAM1RoadModel(nn.Module):
    """
    Autonomous SAM 1 Road Detection Architecture
    - Backbone: Meta SAM 1 ViT-B (frozen, 16x downsampling)
    - Decoder: Multi-stage progressive upsampling decoder
    """
    def __init__(self, checkpoint_path=None, freeze_backbone=True, device="cuda"):
        super().__init__()
        if checkpoint_path is None:
            project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            checkpoint_path = os.path.join(project_dir, "checkpoints", "sam_vit_b_01ec64.pth")

        print(f"Loading SAM 1 ViT-B backbone from {checkpoint_path}...")
        sam = sam_model_registry["vit_b"](checkpoint=checkpoint_path)
        self.encoder = sam.image_encoder

        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            print("Freezing SAM 1 ViT-B backbone...")
            self.encoder.eval()
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.decoder = SAM1RoadDecoder(in_channels=256)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.encoder.eval()
        return self

    def forward(self, images):
        """
        images: (B, 3, 1024, 1024)
        returns: (B, 1, 1024, 1024) road logits
        """
        if self.freeze_backbone:
            with torch.no_grad():
                feat = self.encoder(images)
        else:
            feat = self.encoder(images)

        logits = self.decoder(feat)
        return logits
