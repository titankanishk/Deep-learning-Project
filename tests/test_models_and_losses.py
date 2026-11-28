"""Unit tests for models, orientation head, and topology-preserving losses."""

from __future__ import annotations

import torch
import pytest

from road_topo_net.datasets import SyntheticRoadTopoDataset, collate_road_batch
from road_topo_net.losses import MultiTaskRoadTopoLoss, OrientationLoss, SoftclDiceLoss
from road_topo_net.models import build_model


@pytest.mark.parametrize("model_name", ["dlinknet34_topo", "convnext_fpn_topo"])
def test_model_forward_and_backward_shapes(model_name: str) -> None:
    ds = SyntheticRoadTopoDataset(num_samples=2, image_size=128, max_pairs=16, seed=7)
    batch = collate_road_batch([ds[0], ds[1]])

    model = build_model(model_name, pretrained_backbone=False, use_topo_head=True, num_curve_samples=8)
    outputs = model(batch["image"], batch["src_yx"], batch["dst_yx"])

    assert outputs["road_logits"].shape == (2, 1, 128, 128)
    assert outputs["keypoint_logits"].shape == (2, 1, 128, 128)
    assert outputs["orientation_vec"].shape == (2, 2, 128, 128)
    assert outputs["edge_logits"].shape == (2, 16)

    # Predicted orientation vectors must have unit L2 norm along channel dim
    norms = torch.linalg.norm(outputs["orientation_vec"], dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)

    criterion = MultiTaskRoadTopoLoss()
    loss, logs = criterion(outputs, batch)
    assert torch.isfinite(loss)
    assert "loss_cldice" in logs and "loss_orient" in logs
    loss.backward()


def test_soft_cldice_rewards_connectivity() -> None:
    gt = torch.zeros((1, 1, 64, 64))
    gt[:, :, 30:34, 8:56] = 1.0

    # Continuous line logits vs broken line logits (missing middle 12 px)
    logits_good = torch.where(gt > 0.5, torch.tensor(6.0), torch.tensor(-6.0))
    broken = gt.clone()
    broken[:, :, :, 26:38] = 0.0
    logits_broken = torch.where(broken > 0.5, torch.tensor(6.0), torch.tensor(-6.0))

    cl_loss = SoftclDiceLoss(iters=4)
    assert cl_loss(logits_good, gt).item() < cl_loss(logits_broken, gt).item()


def test_orientation_loss_zero_on_exact_match() -> None:
    gt_ori = torch.zeros((1, 2, 32, 32))
    gt_ori[:, 0] = 1.0  # horizontal cos(0)=1, sin(0)=0
    mask = torch.ones((1, 1, 32, 32))

    ori_loss = OrientationLoss()
    assert ori_loss(gt_ori, gt_ori, mask).item() < 1e-5

    # Orthogonal 90-deg vector has cos(2*pi/2) = -1 -> higher loss
    orth_ori = -gt_ori
    assert ori_loss(orth_ori, gt_ori, mask).item() > 2.0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS unavailable")
def test_mps_forward_pass() -> None:
    device = torch.device("mps")
    model = build_model("convnext_fpn_topo", pretrained_backbone=False, num_curve_samples=8).to(device)
    x = torch.randn(1, 3, 128, 128, device=device)
    src = torch.tensor([[[20.0, 20.0], [40.0, 40.0]]], device=device)
    dst = torch.tensor([[[20.0, 60.0], [80.0, 80.0]]], device=device)
    out = model(x, src, dst)
    assert out["road_logits"].device.type == "mps"
    assert out["edge_logits"].shape == (1, 2)
