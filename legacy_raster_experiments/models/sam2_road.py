import os
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.GELU()
        )

    def forward(self, x):
        return self.block(x)

class RoadFPNDecoder(nn.Module):
    """
    Lightweight, fast FPN segmentation head for SAM 2 multi-scale features.
    Processes stride 16, stride 8, and stride 4 features from Hiera image encoder.
    """
    def __init__(self, in_channels=256):
        super().__init__()
        # Top-down feature refinement
        self.conv3 = ConvBlock(in_channels, 128)
        self.conv2 = ConvBlock(in_channels + 128, 64)
        self.conv1 = ConvBlock(in_channels + 64, 32)

        # Final 4x upsampler to match input resolution
        self.final_head = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1)
        )

    def forward(self, fpn_features):
        # fpn_features: [f1 (stride 4), f2 (stride 8), f3 (stride 16)]
        f1, f2, f3 = fpn_features

        # Process deepest feature (stride 16)
        x3 = self.conv3(f3)
        up3 = F.interpolate(x3, size=f2.shape[-2:], mode="bilinear", align_corners=False)

        # Merge with stride 8
        cat2 = torch.cat([up3, f2], dim=1)
        x2 = self.conv2(cat2)
        up2 = F.interpolate(x2, size=f1.shape[-2:], mode="bilinear", align_corners=False)

        # Merge with stride 4
        cat1 = torch.cat([up2, f1], dim=1)
        x1 = self.conv1(cat1)

        # Upsample 4x back to input image size
        logits = self.final_head(x1)
        return logits

class SAM2RoadModel(nn.Module):
    """
    Autonomous SAM 2 Road Detection Model (Option A)
    - Backbone: Pre-trained SAM 2 Hiera Vision Transformer
    - Decoder: Multi-Scale Road FPN Head
    """
    def __init__(self, sam2_cfg="configs/sam2.1/sam2.1_hiera_t.yaml",
                 sam2_ckpt=None,
                 freeze_backbone=True,
                 device="cuda"):
        super().__init__()
        from sam2.build_sam import build_sam2

        if sam2_ckpt is None:
            # Default to local tiny checkpoint in sam2_repo
            project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            sam2_ckpt = os.path.join(project_dir, "sam2_repo", "checkpoints", "sam2.1_hiera_tiny.pt")

        print(f"Loading SAM 2 backbone from {sam2_ckpt}...")
        self.sam2 = build_sam2(sam2_cfg, sam2_ckpt, device=device)
        self.encoder = self.sam2.image_encoder

        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            print("Freezing SAM 2 Hiera image encoder (eval mode, zero grad)...")
            self.encoder.eval()
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.decoder = RoadFPNDecoder(in_channels=256)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            # Ensure encoder always stays in eval mode (e.g. for BatchNorm / Dropout)
            self.encoder.eval()
        return self

    def forward(self, images):
        """
        images: (B, 3, H, W) normalized tensor
        returns: (B, 1, H, W) binary road logits
        """
        if self.freeze_backbone:
            with torch.no_grad():
                out = self.encoder(images)
        else:
            out = self.encoder(images)

        fpn_features = out["backbone_fpn"]
        logits = self.decoder(fpn_features)
        return logits

