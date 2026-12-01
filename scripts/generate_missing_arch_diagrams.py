#!/usr/bin/env python3
"""Generate clean, consistent per-experiment & final-model architectural PNGs matching Docs/figures/arch_*.png."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parents[1] / "Docs" / "figures"

PALETTE = {
    "blue": ("#DBEAFE", "#1D4ED8", "#1E3A8A"),
    "teal": ("#CCFBF1", "#0F766E", "#134E4A"),
    "amber": ("#FEF3C7", "#B45309", "#78350F"),
    "purple": ("#EDE9FE", "#6D28D9", "#4C1D95"),
    "slate": ("#F1F5F9", "#64748B", "#0F172A"),
    "red": ("#FEE2E2", "#B91C1C", "#7F1D1D"),
    "green": ("#DCFCE7", "#15803D", "#14532D"),
}


def _draw_box(ax, x, y, w, h, title, body, tone="blue"):
    fc, ec, tc = PALETTE[tone]
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.025",
        linewidth=2.0, edgecolor=ec, facecolor=fc, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=tc, linespacing=1.2, zorder=3)
    ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center",
            fontsize=8.6, color="#1E293B", linespacing=1.32, zorder=3)


def _draw_arrow(ax, x0, y0, x1, y1, label="", color="#1E293B", rad=0.0, dy=0.025):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.30,head_length=0.45",
            lw=2.0, color=color, shrinkA=3, shrinkB=3,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=4,
    )
    if label:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        ax.text(mx, my + dy, label, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
                zorder=5)


def _build_diagram(filename, header, boxes, arrows, banner, banner_tone="slate"):
    fig, ax = plt.subplots(figsize=(15.0, 5.8), facecolor="#FFFFFF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    outer = FancyBboxPatch(
        (0.012, 0.02), 0.976, 0.96,
        boxstyle="round,pad=0.0,rounding_size=0.025",
        linewidth=2.0, edgecolor="#2563EB", facecolor="#F8FAFC", zorder=1,
    )
    ax.add_patch(outer)
    ax.text(0.5, 0.92, header, ha="center", va="center",
            fontsize=13.0, fontweight="bold", color="#1E3A8A", zorder=3)

    for b in boxes:
        _draw_box(ax, *b)
    for a in arrows:
        _draw_arrow(ax, *a)

    fc, ec, tc = PALETTE[banner_tone]
    foot = FancyBboxPatch(
        (0.032, 0.052), 0.936, 0.145,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        linewidth=1.8, edgecolor=ec, facecolor=fc, zorder=2,
    )
    ax.add_patch(foot)
    ax.text(0.5, 0.125, banner, ha="center", va="center",
            fontsize=9.3, fontweight="bold", color=tc, linespacing=1.35, zorder=3)

    out_path = OUT_DIR / filename
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Exp 1
    _build_diagram(
        "arch_exp1_pair_scale.png",
        "Exp 1 (b5f7e7fc7acd): PairScaleFusion — Stride-4 Decoder Endpoint Features -> TopoNet",
        [
            (0.035, 0.41, 0.175, 0.42, "SAM ViT-B (Blk 11)", "16x16 grid (16 m/px)\nBlurs narrow alleys", "blue"),
            (0.265, 0.56, 0.215, 0.28, "Map Decoder (s=4)", "64x64 fine feature map\n(4 m/px) + Road/KP masks", "blue"),
            (0.265, 0.25, 0.215, 0.25, "Base TopoNet Pair", "ViT Blk-11 at (u, v) +\n150-pt line (408 -> 128)", "slate"),
            (0.545, 0.44, 0.205, 0.40, "PairScaleFusion", "Samples stride-4 at (u, v)\n[u, v, |u-v|, u*v, geom]\nGate sigma(g) * zero-init", "teal"),
            (0.805, 0.41, 0.160, 0.42, "Transformer\n& Edge Score", "3-layer Self-Attn\n(d=128) -> Edge Prob", "purple"),
        ],
        [
            (0.210, 0.68, 0.265, 0.70, "", "#1D4ED8", 0.0, 0.0),
            (0.210, 0.50, 0.265, 0.38, "", "#475569", 0.0, 0.0),
            (0.480, 0.70, 0.545, 0.68, "s=4", "#0F766E", 0.0, 0.03),
            (0.750, 0.64, 0.805, 0.64, "+ res", "#0F766E", 0.0, 0.03),
            (0.480, 0.34, 0.805, 0.48, "base pair", "#475569", -0.16, -0.045),
        ],
        "Result: Val TOPO F1 +0.0036 (0.8803 -> 0.8839), Vegas +0.0090 (0.9165)\nFailure: saturated train_topo_loss (~0.0005) shrank learned gate 0.50 -> 0.17; Val APLS dropped -0.0065",
        banner_tone="amber",
    )

    # Exp 2
    _build_diagram(
        "arch_exp2_corridor.png",
        "Exp 2 (05c11a79e59a): Exp 1 + MultiWidthCorridor — Wide Parallel Strips Across Candidate Edge",
        [
            (0.035, 0.41, 0.175, 0.42, "Map Decoder", "Predicted Road + KP\nheatmaps (256x256)", "blue"),
            (0.270, 0.56, 0.215, 0.28, "PairScaleFusion (Exp 1)", "Stride-4 features at\nendpoints (u, v)", "teal"),
            (0.270, 0.25, 0.215, 0.25, "MultiWidthCorridor", "5 lateral strips along u->v:\nw = {0, +-2.5, +-5.5} px", "amber"),
            (0.555, 0.28, 0.200, 0.54, "1D Conv + 3-Zone Pool", "Pools start / mid / end\nZero-init residual added\nto Base TopoNet Pair", "purple"),
            (0.810, 0.41, 0.155, 0.42, "Edge Classifier", "Predicts edge\nconnectivity", "slate"),
        ],
        [
            (0.210, 0.69, 0.270, 0.70, "s=4", "#0F766E", 0.0, 0.03),
            (0.210, 0.50, 0.270, 0.38, "masks", "#B45309", 0.0, -0.03),
            (0.485, 0.70, 0.555, 0.66, "", "#0F766E", 0.0, 0.0),
            (0.485, 0.37, 0.555, 0.43, "11-px", "#B45309", 0.0, -0.03),
            (0.755, 0.60, 0.810, 0.60, "+ res", "#6D28D9", 0.0, 0.03),
        ],
        "Result: Shanghai Val F1 hit 0.8644 (+0.0060)\nFailure: 11-px wide strip bled into neighboring parallel alleys in Paris (Paris F1 -0.0413, Paris_24 APLS 0.798 -> 0.496)",
        banner_tone="red",
    )

    # Exp 3
    _build_diagram(
        "arch_exp3_endpoint_radar.png",
        "Exp 3 (0ddc3c144c86): EndpointLocalContext — Replacing Wide Mid Bleed with Polar Radar",
        [
            (0.035, 0.41, 0.175, 0.42, "Road & KP Masks", "Sharp full-res masks\naround endpoints u, v", "blue"),
            (0.275, 0.41, 0.245, 0.42, "Endpoint Polar Radar", "Edge-aligned rings at u & v:\nr = {4, 10} px x 8 angles\n+ exact center pixel", "purple"),
            (0.585, 0.41, 0.180, 0.42, "Zero-Init MLP\n+ Base Pair", "Encodes corner turning\nWITHOUT wide bleed\n(+ PairScale + Corridor)", "teal"),
            (0.815, 0.41, 0.150, 0.42, "Transformer\n& Edge Score", "Outputs sharp\nedge prediction", "slate"),
        ],
        [
            (0.210, 0.62, 0.275, 0.62, "rings", "#6D28D9", 0.0, 0.03),
            (0.520, 0.62, 0.585, 0.62, "radar", "#0F766E", 0.0, 0.03),
            (0.765, 0.62, 0.815, 0.62, "+ res", "#1E293B", 0.0, 0.03),
        ],
        "Result: Paris Val F1 surged +0.0479 (0.7584 -> 0.8063!) & Endpoint Recall hit 0.5969\nLimitation: Still stacked on Exp 2's wide corridor strip, dragging down overall Shanghai & Khartoum APLS",
        banner_tone="green",
    )

    # Exp 4
    _build_diagram(
        "arch_exp4_vit_mid.png",
        "Exp 4 (93aafa0ec98e): Joint PairScale + FineSpatial + ViT Block 5 Skip -> TopoNet",
        [
            (0.035, 0.41, 0.175, 0.42, "SAM ViT-B Backbone", "Block 5 (768-d) +\nBlock 11 (256-d)", "blue"),
            (0.265, 0.56, 0.215, 0.28, "Map Decoder (Untouched)", "Gets Blk 11 ONLY\nRoad IoU stays 0.6685\n(~12.6% GT edges no dot)", "slate"),
            (0.265, 0.25, 0.215, 0.25, "ViTMidAdapter (Blk 5)", "1x1 LN+GELU + 3x3\nzero-init (norm -> 3.66)", "teal"),
            (0.545, 0.41, 0.215, 0.42, "FineSpatial + PairScale", "Fuses Blk-5 adapter +\nstride-4 decoder + base\ninto TopoNet queries", "purple"),
            (0.810, 0.41, 0.155, 0.42, "Transformer\n& Edge Score", "Best Val TOPO F1\n& Strong DeepGlobe", "green"),
        ],
        [
            (0.210, 0.68, 0.265, 0.70, "Blk 11", "#475569", 0.0, 0.03),
            (0.210, 0.48, 0.265, 0.37, "Blk 5", "#0F766E", 0.0, -0.03),
            (0.480, 0.68, 0.545, 0.66, "s=4", "#475569", 0.0, 0.03),
            (0.480, 0.38, 0.545, 0.52, "bypass", "#0F766E", 0.0, -0.035),
            (0.760, 0.62, 0.810, 0.62, "probs", "#15803D", 0.0, 0.03),
        ],
        "Result: Best Val TOPO F1 (0.8848), Test Paris +3.75% F1, DeepGlobe Zero-Shot IoU +10.5% (0.1801)\nBottleneck: Decoder received zero mid-ViT signal -> Mask IoU & missing-node edges stayed frozen!",
        banner_tone="green",
    )

    # Exp 5
    _build_diagram(
        "arch_exp5_highres_cldice.png",
        "Exp 5 (876a8a5e9f8d, Ep 1): HighResStemSkip + ViT [5, 8] -> Decoder & TopoNet + Soft-clDice",
        [
            (0.035, 0.55, 0.180, 0.28, "RGB + ViT [5, 8, 11]", "Mid-ViT blocks [5, 8]\nsent to Decoder + Topo", "blue"),
            (0.035, 0.25, 0.180, 0.24, "HighResStemSkip (71K)", "Raw RGB Conv skips at\ns=2 (2 m/px) & s=4 (4 m/px)", "amber"),
            (0.280, 0.38, 0.240, 0.44, "Decoder + FineMix +\nTopology Losses", "Road: BCE + 0.04 Dice +\n0.06 Soft-clDice (iter=3)\nKP: BCE + 0.03 KP Dice", "teal"),
            (0.585, 0.38, 0.200, 0.44, "Priority NMS (8/16 px)\n& Anti-Sat TopoNet", "Mask-Gap holes (p=0.5)\nJitter 1.5px, 3x Topo loss\n(KP blobs suppress road dots!)", "red"),
            (0.830, 0.38, 0.135, 0.44, "Graph Output", "456 comps\n(lowest splits\nat 40% train!)", "slate"),
        ],
        [
            (0.215, 0.69, 0.280, 0.69, "ViT [5,8]", "#0F766E", 0.0, 0.03),
            (0.215, 0.37, 0.280, 0.50, "s=2,4", "#B45309", 0.0, -0.03),
            (0.520, 0.60, 0.585, 0.60, "masks", "#B91C1C", 0.0, 0.03),
            (0.785, 0.60, 0.830, 0.60, "graph", "#475569", 0.0, 0.03),
        ],
        "Breakthrough: Best Mask Recall (0.8761), Curvature F1 (0.892/0.900/0.902) & Paris APLS (0.9196)\nFailure: 0.03 KP Dice widened keypoint blobs (KP Prec 0.455 -> 0.408), causing NMS to crowd road dots",
        banner_tone="amber",
    )

    # Model 1
    _build_diagram(
        "arch_model1_bridge_closure.png",
        "Model 1 (BridgeClosureNet): Stage-4 Topology-Conditioned Post-Processor (on Model 2 b28b2d36e4aa)",
        [
            (0.032, 0.41, 0.180, 0.42, "Stage-3 Graph G_0\n+ Masks (Model 2)", "Base graph G_0 nodes/edges\n+ Road & KP probability maps", "blue"),
            (0.272, 0.41, 0.220, 0.42, "Topological Gate", "Selects pairs (u, v) where:\n- R <= 96 px & deg <= 1\n- diff comp OR detour > 3.5x", "amber"),
            (0.552, 0.41, 0.210, 0.42, "30-d Symmetric Feats +\nBridgeClosureNet (~50K)", "Degree, detour, cosine turn,\nroad/kp chord stats, r=6 rings\nLN + ResMLP (hidden=128)", "purple"),
            (0.815, 0.41, 0.155, 0.42, "Val Sweep &\nSafe Merge", "Add bridges >= tau\nMax Val 0.5*(F1+APLS)\nSelected tau=1.01", "red"),
        ],
        [
            (0.212, 0.62, 0.272, 0.62, "11.5K Val", "#B45309", 0.0, 0.03),
            (0.492, 0.62, 0.552, 0.62, "4.8% pos", "#6D28D9", 0.0, 0.03),
            (0.762, 0.62, 0.815, 0.62, "p_bridge", "#B91C1C", 0.0, 0.03),
        ],
        "Outcome: @tau=0.85 (+199 bridges) Val F1 nudged 0.8789 -> 0.8791, yet ~95% non-bridge parallel pairs\ncaused false shortcuts (Val APLS 0.8865 -> 0.8836), so honest Val selection safely kept tau=1.01 (+0 edges)",
        banner_tone="red",
    )

    # Model 2
    _build_diagram(
        "arch_model2_decoupled_head.png",
        "Model 2 (b28b2d36e4aa, 5 Ep = 6,615 steps): Asymmetric Head-Decoupled SAM-Road++ — BEST TEST MODEL",
        [
            (0.032, 0.56, 0.195, 0.28, "Mild RGB Shadows +\nSAM ViT-B [5] + [11]", "Train shadow (p=0.35, 20-40%)\n+ HighResStemSkip (2m, 4m)", "blue"),
            (0.032, 0.24, 0.195, 0.25, "Shared Map Decoder\n-> Keypoints ONLY", "Clean BCE ONLY (KP Dice=0)\nDETACH_ROAD_BASE=True\nZero keypoint blur!", "teal"),
            (0.295, 0.39, 0.235, 0.44, "AsymmetricRoadDecoderHead\n(Dedicated Road Residual)", "s=4 -> s=2 -> s=1 refine\nFuses HighResStem + ViT Blk 5\nBCE + 0.04 Dice + 0.06 clDice\n(Isolated from Keypoint loss!)", "green"),
            (0.590, 0.39, 0.185, 0.44, "Clean TopoNet++\n(Exp 4 + Exp 3 Radar)", "PairScale + FineSpatial +\nEndpointPolarContext\n(NO 11-px bleed) + RoadGaps", "purple"),
            (0.825, 0.39, 0.145, 0.44, "Best Test Graph", "Test APLS: 0.7204\nTest TOPO F1: 0.8056\nParis +0.031\nShang +0.019", "green"),
        ],
        [
            (0.227, 0.68, 0.295, 0.68, "stem+B5", "#15803D", 0.0, 0.03),
            (0.227, 0.36, 0.295, 0.50, "detached", "#0F766E", 0.0, -0.03),
            (0.530, 0.61, 0.590, 0.61, "masks", "#6D28D9", 0.0, 0.03),
            (0.775, 0.61, 0.825, 0.61, "probs", "#15803D", 0.0, 0.03),
        ],
        "BEST HELD-OUT TEST MODEL: Beat ALL prior runs — Test APLS 0.7204 (+0.0064 vs Base, +0.0119 vs Official E10)\nTest TOPO F1 0.8056 | Val Mod/Sharp Curvature F1 0.9023 / 0.9051 | DeepGlobe IoU 0.1771 (+8.7% rel.)",
        banner_tone="green",
    )


if __name__ == "__main__":
    main()
