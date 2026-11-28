"""Model registry for road_topo_net."""

from __future__ import annotations

import torch.nn as nn

from road_topo_net.models.convnext_topo import ConvNeXtFPNTopo
from road_topo_net.models.dlinknet_topo import DLinkNet34MultiTask

MODEL_REGISTRY = {
    "dlinknet34_topo": DLinkNet34MultiTask,
    "convnext_fpn_topo": ConvNeXtFPNTopo,
}


def build_model(name: str, **kwargs) -> nn.Module:
    """Instantiates a registered road topology model by name."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)
