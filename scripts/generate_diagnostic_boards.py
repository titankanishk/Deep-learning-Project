#!/usr/bin/env python3
"""Build all-city diagnostic sheets (incl. Model 2), per-experiment 2x5 boards, and a lightweight GitHub showcase."""

import csv
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
SAMPLES = PROJECT / "samples"
DOCS_FIGURES = PROJECT / "Docs" / "figures"
EXP_FIGURES = DOCS_FIGURES / "experiments"
PER_EXP_SAMPLES = SAMPLES / "per_experiment"
GITHUB_SHOWCASE = SAMPLES / "github_showcase"

EXPERIMENTS = [
    ("01_official_e10", "Official E10 Baseline"),
    ("02_roadplus_ref", "SAM-Road++ 5ep Reference"),
    ("03_baseline_0f2622", "Controlled Baseline (0f2622)"),
    ("04_phase1_7ab6d3", "Phase 1 Curved (7ab6d3)"),
    ("05_exp1_b5f7e7", "Exp 1: PairScaleFusion (b5f7e7)"),
    ("06_exp2_05c11a", "Exp 2: +MultiWidth Corridor (05c11a)"),
    ("07_exp3_0ddc3c", "Exp 3: +Endpoint Radar (0ddc3c)"),
    ("08_exp4_93aafa", "Exp 4: +ViT Mid Block 5 (93aafa)"),
    ("09_exp5_876a8a", "Exp 5: HighResStem + clDice (876a8a)"),
    ("10_exp6_3f4db2", "Exp 6: Shadow/Gap/Focal (3f4db2)"),
    ("11_exp6_cal_3f4db2", "Exp 6 Calibrated (T=0.55, R=0.28)"),
    ("12_model2_b28b2d", "Model 2: Asymmetric Decoupled Head (b28b2d)"),
]

CITY_TILES = {
    "AOI_2_Vegas": [("AOI_2_Vegas_1308", "val"), ("AOI_2_Vegas_360", "test"), ("AOI_2_Vegas_133", "test")],
    "AOI_3_Paris": [("AOI_3_Paris_24", "val"), ("AOI_3_Paris_322", "val"), ("AOI_3_Paris_406", "test")],
    "AOI_4_Shanghai": [("AOI_4_Shanghai_485", "val"), ("AOI_4_Shanghai_645", "val"), ("AOI_4_Shanghai_879", "test")],
    "AOI_5_Khartoum": [("AOI_5_Khartoum_386", "val"), ("AOI_5_Khartoum_313", "val"), ("AOI_5_Khartoum_400", "test")],
}

CITY_SPECS = [
    (
        "AOI_2_Vegas",
        "viz_vegas_diagnostics.png",
        "AOI_2_Vegas Multi-Tile Diagnostics Across Baselines, Exp 4, Exp 6 Cal & Model 2",
        [
            ("Official E10", "01_official_e10"),
            ("Baseline (0f2622)", "03_baseline_0f2622"),
            ("Exp 4 (93aafa)", "08_exp4_93aafa"),
            ("Exp 6 Cal (.55/.28)", "11_exp6_cal_3f4db2"),
            ("Model 2 (b28b2d)", "12_model2_b28b2d"),
        ],
    ),
    (
        "AOI_3_Paris",
        "viz_paris_diagnostics.png",
        "AOI_3_Paris Multi-Tile Diagnostics: Narrow Alleys Across Corridor, Radar, Exp 4 & Model 2",
        [
            ("Official E10", "01_official_e10"),
            ("Baseline (0f2622)", "03_baseline_0f2622"),
            ("Exp 3 +Radar", "07_exp3_0ddc3c"),
            ("Exp 4 (93aafa)", "08_exp4_93aafa"),
            ("Model 2 (b28b2d)", "12_model2_b28b2d"),
        ],
    ),
    (
        "AOI_4_Shanghai",
        "viz_shanghai_diagnostics.png",
        "AOI_4_Shanghai Multi-Tile Diagnostics: Bridges & Shadows Across Exp 4, Exp 5 & Model 2",
        [
            ("Official E10", "01_official_e10"),
            ("Baseline (0f2622)", "03_baseline_0f2622"),
            ("Exp 4 (93aafa)", "08_exp4_93aafa"),
            ("Exp 5 (876a8a)", "09_exp5_876a8a"),
            ("Model 2 (b28b2d)", "12_model2_b28b2d"),
        ],
    ),
    (
        "AOI_5_Khartoum",
        "viz_khartoum_arid_diagnostics.png",
        "AOI_5_Khartoum Multi-Tile Diagnostics: Arid Blocks Across Baseline, Exp 3/4, Exp 6 Cal & Model 2",
        [
            ("Baseline (0f2622)", "03_baseline_0f2622"),
            ("Exp 3 +Radar", "07_exp3_0ddc3c"),
            ("Exp 4 (93aafa)", "08_exp4_93aafa"),
            ("Exp 6 Cal (.55/.28)", "11_exp6_cal_3f4db2"),
            ("Model 2 (b28b2d)", "12_model2_b28b2d"),
        ],
    ),
]


def _read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _load_metrics_map() -> dict[tuple[str, str], dict]:
    out = {}
    with (SAMPLES / "summary_metrics_table.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            out[(row["tile_id"], row["exp_slug"])] = row
    return out


def _fmt_metric_line(row: dict | None, is_dg: bool = False) -> str:
    if not row:
        return ""
    iou = float(row["iou"])
    cl = float(row["cldice"])
    if is_dg or not row.get("apls"):
        return f"IoU={iou:.3f} | cl={cl:.3f}"
    apls = float(row["apls"])
    return f"APLS={apls:.3f} | IoU={iou:.2f}"


def _tile_dir(dataset: str, group: str, tile_id: str) -> Path:
    if dataset == "spacenet":
        return SAMPLES / "spacenet" / group / tile_id
    return SAMPLES / "deepglobe" / tile_id


def build_city_diagnostics(metrics_map: dict):
    """Build 3x7 diagnostic panels (Input, GT Graph, + 5 models incl. Model 2) for every SpaceNet city."""
    for city, fig_name, suptitle, model_cols in CITY_SPECS:
        tiles = CITY_TILES[city]
        ncols = 2 + len(model_cols)  # Input + GT + 5 models = 7
        nrows = len(tiles)
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.25, nrows * 3.7), facecolor="#F8FAFC")
        for r_i, (tid, split_short) in enumerate(tiles):
            tdir = _tile_dir("spacenet", city, tid)
            panels = [
                (f"{tid}\nInput RGB ({split_short})", _read_rgb(tdir / "raw_rgb.png")),
                ("GT Road Graph\n(Cyan/Green)", _read_rgb(tdir / "gt_graph.png")),
            ]
            for label, slug in model_cols:
                m_line = _fmt_metric_line(metrics_map.get((tid, slug)))
                panels.append((f"{label}\n{m_line}", _read_rgb(tdir / f"pred_graph_{slug}.png")))
            for c_i, (title, img) in enumerate(panels):
                ax = axes[r_i, c_i]
                ax.imshow(img)
                ax.set_title(title, fontsize=9.0, fontweight="bold", color="#0F172A", pad=6)
                ax.axis("off")

        fig.suptitle(suptitle, fontsize=13.5, fontweight="bold", color="#0F172A", y=0.98)
        fig.subplots_adjust(left=0.012, right=0.988, bottom=0.015, top=0.90, wspace=0.045, hspace=0.23)
        out_docs = DOCS_FIGURES / fig_name
        out_city = SAMPLES / "spacenet" / city / f"{city.lower()}_summary_panel.png"
        fig.savefig(out_docs, dpi=125, bbox_inches="tight", facecolor=fig.get_facecolor())
        fig.savefig(out_city, dpi=125, bbox_inches="tight", facecolor=fig.get_facecolor())
        if city == "AOI_5_Khartoum":
            fig.savefig(SAMPLES / "spacenet" / city / "khartoum_summary_panel.png", dpi=125, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"Saved city diagnostic: {out_docs}")


def build_per_experiment_boards(metrics_map: dict):
    """Build one 2x5 cross-dataset board (Row 1: all 4 SpaceNet cities; Row 2: 5 DeepGlobe scenes) for GT + all 12 exps."""
    EXP_FIGURES.mkdir(parents=True, exist_ok=True)
    PER_EXP_SAMPLES.mkdir(parents=True, exist_ok=True)

    sn_cols = [
        ("AOI_2_Vegas", "AOI_2_Vegas_360", "Vegas 360 (Test)"),
        ("AOI_3_Paris", "AOI_3_Paris_406", "Paris 406 (Test)"),
        ("AOI_4_Shanghai", "AOI_4_Shanghai_879", "Shanghai 879 (Test)"),
        ("AOI_5_Khartoum", "AOI_5_Khartoum_386", "Khartoum 386 (Val)"),
        ("AOI_5_Khartoum", "AOI_5_Khartoum_400", "Khartoum 400 (Test)"),
    ]
    dg_cols = [
        ("229907", "DeepGlobe 229907"),
        ("140314", "DeepGlobe 140314"),
        ("237186", "DeepGlobe 237186"),
        ("332524", "DeepGlobe 332524"),
        ("329892", "DeepGlobe 329892"),
    ]

    # 1. Ground Truth reference board
    fig, axes = plt.subplots(2, 5, figsize=(18.5, 8.2), facecolor="#F8FAFC")
    for c_i, (city, tid, title) in enumerate(sn_cols):
        tdir = _tile_dir("spacenet", city, tid)
        axes[0, c_i].imshow(_read_rgb(tdir / "gt_graph.png"))
        axes[0, c_i].set_title(f"{title}\nGround Truth Graph", fontsize=9.5, fontweight="bold", color="#0F172A", pad=6)
        axes[0, c_i].axis("off")
    for c_i, (stem, title) in enumerate(dg_cols):
        tdir = _tile_dir("deepglobe", "", stem)
        axes[1, c_i].imshow(_read_rgb(tdir / "gt_overlay.png"))
        axes[1, c_i].set_title(f"{title}\nGround Truth Mask", fontsize=9.5, fontweight="bold", color="#0F172A", pad=6)
        axes[1, c_i].axis("off")
    fig.suptitle(
        "Ground Truth Reference: SpaceNet (All 4 Cities incl. Khartoum) & DeepGlobe Evaluation Tiles",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.88, wspace=0.05, hspace=0.24)
    for out_p in [EXP_FIGURES / "exp_00_ground_truth_reference.png", PER_EXP_SAMPLES / "exp_00_ground_truth_reference.png"]:
        fig.savefig(out_p, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. One 2x5 board for every experiment (01..12)
    for slug, label in EXPERIMENTS:
        fig, axes = plt.subplots(2, 5, figsize=(18.5, 8.2), facecolor="#F8FAFC")
        for c_i, (city, tid, title) in enumerate(sn_cols):
            tdir = _tile_dir("spacenet", city, tid)
            m = _fmt_metric_line(metrics_map.get((tid, slug)), is_dg=False)
            axes[0, c_i].imshow(_read_rgb(tdir / f"pred_graph_{slug}.png"))
            axes[0, c_i].set_title(f"{title}\n{m}", fontsize=9.2, fontweight="bold", color="#0F172A", pad=6)
            axes[0, c_i].axis("off")
        for c_i, (stem, title) in enumerate(dg_cols):
            tdir = _tile_dir("deepglobe", "", stem)
            m = _fmt_metric_line(metrics_map.get((f"{stem}_sat", slug)), is_dg=True)
            axes[1, c_i].imshow(_read_rgb(tdir / f"pred_graph_{slug}.png"))
            axes[1, c_i].set_title(f"{title}\n{m}", fontsize=9.2, fontweight="bold", color="#0F172A", pad=6)
            axes[1, c_i].axis("off")
        fig.suptitle(
            f"{label} — SpaceNet (All 4 Cities) & DeepGlobe Zero-Shot Graph Extractions",
            fontsize=13.5, fontweight="bold", color="#0F172A", y=0.98,
        )
        fig.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.88, wspace=0.05, hspace=0.24)
        for out_p in [EXP_FIGURES / f"exp_{slug}.png", PER_EXP_SAMPLES / f"exp_{slug}.png"]:
            fig.savefig(out_p, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"Saved per-experiment board: exp_{slug}.png")


def build_github_showcase():
    """Populate samples/github_showcase/ with standalone sample PNGs across both datasets & all 4 SpaceNet cities."""
    if GITHUB_SHOWCASE.exists():
        shutil.rmtree(GITHUB_SHOWCASE)

    key_models = ["01_official_e10", "03_baseline_0f2622", "08_exp4_93aafa", "10_exp6_3f4db2", "12_model2_b28b2d"]

    sn_pick = [
        ("AOI_2_Vegas", "AOI_2_Vegas_360"),
        ("AOI_3_Paris", "AOI_3_Paris_24"),
        ("AOI_3_Paris", "AOI_3_Paris_406"),
        ("AOI_4_Shanghai", "AOI_4_Shanghai_485"),
        ("AOI_4_Shanghai", "AOI_4_Shanghai_879"),
        ("AOI_5_Khartoum", "AOI_5_Khartoum_386"),
        ("AOI_5_Khartoum", "AOI_5_Khartoum_400"),
    ]
    for city, tid in sn_pick:
        src = SAMPLES / "spacenet" / city / tid
        dst = GITHUB_SHOWCASE / "spacenet" / city / tid
        dst.mkdir(parents=True, exist_ok=True)
        for fname in ["raw_rgb.png", "gt_mask.png", "gt_graph.png", "comparison_grid.png"]:
            shutil.copy2(src / fname, dst / fname)
        for slug in key_models:
            shutil.copy2(src / f"pred_graph_{slug}.png", dst / f"pred_graph_{slug}.png")

    dg_pick = ["229907", "140314", "237186"]
    for stem in dg_pick:
        src = SAMPLES / "deepglobe" / stem
        dst = GITHUB_SHOWCASE / "deepglobe" / stem
        dst.mkdir(parents=True, exist_ok=True)
        for fname in ["raw_sat.png", "gt_mask.png", "gt_overlay.png", "comparison_grid.png"]:
            shutil.copy2(src / fname, dst / fname)
        for slug in key_models:
            shutil.copy2(src / f"pred_graph_{slug}.png", dst / f"pred_graph_{slug}.png")
            shutil.copy2(src / f"pred_error_overlay_{slug}.png", dst / f"pred_error_overlay_{slug}.png")

    readme = [
        "# Curated GitHub Visual Showcase (SpaceNet All 4 Cities & DeepGlobe)",
        "",
        "Lightweight subset of standalone sample images + 14-panel `comparison_grid.png` sheets pushed directly to GitHub:",
        "- `spacenet/`: `AOI_2_Vegas_360`, `AOI_3_Paris_24`, `AOI_3_Paris_406`, `AOI_4_Shanghai_485`, `AOI_4_Shanghai_879`, `AOI_5_Khartoum_386`, `AOI_5_Khartoum_400`",
        "- `deepglobe/`: `229907`, `140314`, `237186` (`raw_sat`, `gt_mask`, `gt_overlay`, TopoNet `pred_graph_*`, TP/FP/FN `pred_error_overlay_*`, and 14-panel `comparison_grid.png`)",
        "",
        "Full all-city & per-experiment boards live in `Docs/figures/` (`viz_*_diagnostics.png` and `Docs/figures/experiments/exp_*.png`).",
    ]
    (GITHUB_SHOWCASE / "README.md").write_text("\n".join(readme) + "\n")
    print(f"Staged curated GitHub showcase in {GITHUB_SHOWCASE}")


def main():
    metrics_map = _load_metrics_map()
    build_city_diagnostics(metrics_map)
    build_per_experiment_boards(metrics_map)
    build_github_showcase()
    print("All diagnostic boards and GitHub showcase images complete!")


if __name__ == "__main__":
    main()
