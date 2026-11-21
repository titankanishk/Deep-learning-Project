#!/usr/bin/env python3
"""Zero-shot DeepGlobe evaluation; skeleton graph measures are explicitly noisy."""

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

PROJECT = Path(__file__).resolve().parents[1]
SAM_ROAD = PROJECT / "sam_road"
sys.path.insert(0, str(SAM_ROAD))

from model import SAMRoad
from utils import load_config


def _load_model(config_path, checkpoint, device):
    config = load_config(config_path)
    if config.get("ROAD_PLUS", False) or config.get("TOPONET_VERSION") == "road_plus":
        from model_roadplus import SAMRoadplus
        model = SAMRoadplus(config)
    else:
        model = SAMRoad(config)
    state = torch.load(checkpoint, map_location="cpu")
    state = state.get("state_dict", state)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model, config


def _predict_road(model, config, image, device, patches_per_edge=4):
    patch = int(config["PATCH_SIZE"])
    height, width = image.shape[:2]
    xs = np.linspace(0, max(0, width - patch), patches_per_edge).round().astype(int)
    ys = np.linspace(0, max(0, height - patch), patches_per_edge).round().astype(int)
    patch_info = [(x, y) for y in ys for x in xs]
    batch_size = int(config.get("INFER_BATCH_SIZE", 16))
    accum = np.zeros((height, width), dtype=np.float32)
    count = np.zeros((height, width), dtype=np.float32)

    for start in range(0, len(patch_info), batch_size):
        coordinates = patch_info[start:start + batch_size]
        patches = np.stack([image[y:y + patch, x:x + patch] for x, y in coordinates])
        batch = torch.as_tensor(patches, dtype=torch.float32, device=device)
        with torch.inference_mode():
            if hasattr(model, "topo_net") and (config.get("ROAD_PLUS", False) or config.get("TOPONET_VERSION") == "road_plus"):
                scores, _, _ = model.infer_masks_and_img_features(batch)
            else:
                scores, _ = model.infer_masks_and_img_features(batch)
        roads = scores[..., 1].float().cpu().numpy()
        for road, (x, y) in zip(roads, coordinates):
            accum[y:y + patch, x:x + patch] += road
            count[y:y + patch, x:x + patch] += 1
    return accum / np.maximum(count, 1)


def _binary_metrics(pred, truth, tolerance=3):
    pred = pred.astype(bool)
    truth = truth.astype(bool)
    intersection = np.logical_and(pred, truth).sum()
    union = np.logical_or(pred, truth).sum()
    iou = float(intersection / union) if union else 1.0
    pred_skel, truth_skel = skeletonize(pred), skeletonize(truth)
    pred_skel_n, truth_skel_n = int(pred_skel.sum()), int(truth_skel.sum())
    pred_precision = (float((distance_transform_edt(~truth_skel)[pred_skel] <= tolerance).mean())
                      if pred_skel_n else float(truth_skel_n == 0))
    truth_recall = (float((distance_transform_edt(~pred_skel)[truth_skel] <= tolerance).mean())
                    if truth_skel_n else float(pred_skel_n == 0))
    cl_precision = float(np.logical_and(pred_skel, truth).sum() / pred_skel_n) if pred_skel_n else float(truth_skel_n == 0)
    cl_sensitivity = float(np.logical_and(truth_skel, pred).sum() / truth_skel_n) if truth_skel_n else float(pred_skel_n == 0)
    cldice = (2 * cl_precision * cl_sensitivity / (cl_precision + cl_sensitivity)
              if cl_precision + cl_sensitivity else 0.0)
    pseudo_f1 = (2 * pred_precision * truth_recall / (pred_precision + truth_recall)
                 if pred_precision + truth_recall else 0.0)

    kernel = np.ones((3, 3), dtype=np.uint8)
    pred_degree = cv2.filter2D(pred_skel.astype(np.uint8), -1, kernel) - pred_skel.astype(np.uint8)
    gt_degree = cv2.filter2D(truth_skel.astype(np.uint8), -1, kernel) - truth_skel.astype(np.uint8)
    pred_junctions = int(np.logical_and(pred_skel, pred_degree >= 3).sum())
    gt_junctions = int(np.logical_and(truth_skel, gt_degree >= 3).sum())
    return {
        "iou": iou,
        "cldice": float(cldice),
        "skeleton_pseudo_precision_noisy": pred_precision,
        "skeleton_pseudo_recall_noisy": truth_recall,
        "skeleton_pseudo_f1_noisy": float(pseudo_f1),
        "pred_pseudo_junctions_noisy": pred_junctions,
        "gt_pseudo_junctions_noisy": gt_junctions,
        "pseudo_junction_abs_error_noisy": abs(pred_junctions - gt_junctions),
    }


def _merge_results_csv(run_id, metrics):
    path = SAM_ROAD / "results.csv"
    if not path.exists():
        return
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    found = False
    for row in rows:
        if row.get("run_id") == run_id:
            found = True
            try:
                combined = json.loads(row.get("metrics") or "{}")
            except json.JSONDecodeError:
                combined = {"training_metrics_unparsed": row.get("metrics", "")}
            combined["deepglobe_zero_shot"] = metrics
            row["metrics"] = json.dumps(combined, sort_keys=True)
    if not found:
        raise KeyError(f"run_id {run_id} not found in {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run_id")
    parser.add_argument("--data_dir", default=str(PROJECT / "data/deepglobe_roads/datasetdg/ROAD/eval"))
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--patches_per_edge", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="Optional image limit for a screening evaluation")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; DeepGlobe model evaluation was not started")
    model, config = _load_model(args.config, args.checkpoint, device)
    data_root = Path(args.data_dir)
    image_paths = sorted((data_root / "images").glob("*_sat.jpg"))
    if args.limit:
        image_paths = image_paths[:args.limit]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "deepglobe_metrics.json"

    if result_path.is_file():
        result = json.loads(result_path.read_text())
        aggregate = result.get("metrics", {})
        print(f"DeepGlobe metrics already found at {result_path}; reusing results.")
        run_id = args.run_id or config.get("RUN_ID")
        if run_id:
            _merge_results_csv(run_id, aggregate)
        print(json.dumps({"n_images": result.get("n_images", 0), "metrics": aggregate, "output": str(result_path)}, indent=2))
        return

    per_image = []

    for index, image_path in enumerate(image_paths):
        image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (image.shape[1] // 2, image.shape[0] // 2), interpolation=cv2.INTER_AREA)
        mask_path = data_root / "masks" / f"{image_path.stem.removesuffix('_sat')}_mask.png"
        truth = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if truth is None:
            raise FileNotFoundError(mask_path)
        truth = cv2.resize(truth, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA) >= 128
        prediction = _predict_road(model, config, image, device, args.patches_per_edge) >= args.threshold
        per_image.append({"image": image_path.name, **_binary_metrics(prediction, truth)})
        cv2.imwrite(str(output_dir / f"{image_path.stem}_pred.png"), prediction.astype(np.uint8) * 255)
        if (index + 1) % 100 == 0:
            print(f"Evaluated {index + 1}/{len(image_paths)} DeepGlobe images")

    keys = [key for key in per_image[0] if key != "image"] if per_image else []
    aggregate = {key: float(np.mean([item[key] for item in per_image])) for key in keys}
    result = {
        "dataset": "DeepGlobe eval, zero-shot, downsampled 0.5x to 1 m/px",
        "n_images": len(per_image),
        "pseudo_graph_metrics_are_noisy": True,
        "metrics": aggregate,
        "per_image": per_image,
    }
    result_path = output_dir / "deepglobe_metrics.json"
    result_path.write_text(json.dumps(result, indent=2))
    run_id = args.run_id or config.get("RUN_ID")
    if run_id:
        _merge_results_csv(run_id, aggregate)
    print(json.dumps({"n_images": len(per_image), "metrics": aggregate, "output": str(result_path)}, indent=2))


if __name__ == "__main__":
    main()
