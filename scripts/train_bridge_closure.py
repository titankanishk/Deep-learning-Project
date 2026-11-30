#!/usr/bin/env python3
"""Train and evaluate Model 1 (BridgeClosureNet Stage-4 refiner) on SpaceNet 3."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import os
import rtree
import scipy.spatial
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT = Path(__file__).resolve().parents[1]
CODE_SAM_ROAD = PROJECT / "sam_road"
SAM_ROAD = Path.cwd() if ((Path.cwd() / "spacenet").exists() and (Path.cwd() / "train.py").exists()) else CODE_SAM_ROAD
EXTENSIONS = PROJECT / "extensions"
for _p in (CODE_SAM_ROAD, EXTENSIONS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bridge_closure import (
    BRIDGE_FEATURE_DIM,
    BridgeClosureNet,
    apply_bridge_closures,
    extract_gated_bridge_candidates,
    label_bridge_candidates,
    sat2graph_to_xy,
    xy_to_sat2graph,
)
from dataset import get_patch_info_one_img, read_rgb_img, spacenet_data_partition
import graph_extraction
from model import SAMRoad
from model_roadplus import SAMRoadplus
from utils import load_config


def _load_base_model(config_path, checkpoint_path, device):
    config = load_config(str(config_path))
    is_rp = config.get("ROAD_PLUS", False) or config.get("TOPONET_VERSION", "") == "road_plus"
    net = SAMRoadplus(config) if is_rp else SAMRoad(config)
    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    net.load_state_dict(state, strict=True)
    net.eval().to(device)
    return net, config, is_rp


@torch.inference_mode()
def _infer_tile_with_scores(net, config, is_rp, img_rgb, device, patches_per_edge):
    image_size = img_rgb.shape[0]
    batch_size = int(config.INFER_BATCH_SIZE)
    all_patch_info = get_patch_info_one_img(
        0, image_size, int(config.SAMPLE_MARGIN), int(config.PATCH_SIZE), int(patches_per_edge)
    )
    fused_kp = torch.zeros((image_size, image_size), dtype=torch.float32, device=device)
    fused_road = torch.zeros((image_size, image_size), dtype=torch.float32, device=device)
    counter = torch.zeros((image_size, image_size), dtype=torch.float32, device=device)
    img_features, img_masks, img_orients = [], [], []

    for start in range(0, len(all_patch_info), batch_size):
        batch_info = all_patch_info[start:start + batch_size]
        patches = torch.stack([
            torch.tensor(img_rgb[y0:y1, x0:x1, :], dtype=torch.float32)
            for _, (x0, y0), (x1, y1) in batch_info
        ], dim=0).to(device)
        if is_rp:
            mask_scores, feat, orient = net.infer_masks_and_img_features(patches)
            img_orients.append(orient)
        else:
            mask_scores, feat = net.infer_masks_and_img_features(patches)
        img_features.append(feat)
        img_masks.append(mask_scores.permute(0, 3, 1, 2))
        for idx, (_, (x0, y0), (x1, y1)) in enumerate(batch_info):
            fused_kp[y0:y1, x0:x1] += mask_scores[idx, :, :, 0]
            fused_road[y0:y1, x0:x1] += mask_scores[idx, :, :, 1]
            counter[y0:y1, x0:x1] += 1.0

    kp_u8 = ((fused_kp / counter.clamp_min(1.0)) * 255.0).to(torch.uint8).cpu().numpy()
    road_u8 = ((fused_road / counter.clamp_min(1.0)) * 255.0).to(torch.uint8).cpu().numpy()
    nodes_xy = graph_extraction.extract_graph_points(kp_u8, road_u8, config).astype(np.float32)
    if len(nodes_xy) == 0:
        return nodes_xy, np.zeros((0, 2), dtype=np.int64), {}, road_u8, kp_u8

    idx_rtree = rtree.index.Index()
    for i, (vx, vy) in enumerate(nodes_xy):
        idx_rtree.insert(i, (float(vx), float(vy), float(vx), float(vy)))

    edge_sum = defaultdict(float)
    edge_cnt = defaultdict(float)
    for b_idx, start in enumerate(range(0, len(all_patch_info), batch_size)):
        batch_info = all_patch_info[start:start + batch_size]
        pts_list, pairs_list, valid_list, idx_maps = [], [], [], []
        for _, (x0, y0), (x1, y1) in batch_info:
            p_indices = list(idx_rtree.intersection((x0, y0, x1, y1)))
            idx_maps.append({pi: ai for pi, ai in enumerate(p_indices)})
            n_p = len(p_indices)
            local_pts = nodes_xy[p_indices, :] - np.array([[x0, y0]], dtype=np.float32)
            tree = scipy.spatial.KDTree(local_pts)
            _, knn_idx = tree.query(
                local_pts, k=int(config.MAX_NEIGHBOR_QUERIES) + 1, distance_upper_bound=float(config.NEIGHBOR_RADIUS)
            )
            knn_idx = knn_idx[:, 1:]
            src_idx = np.tile(np.arange(n_p)[:, None], (1, int(config.MAX_NEIGHBOR_QUERIES)))
            valid = knn_idx < n_p
            tgt_idx = np.where(valid, knn_idx, src_idx)
            pts_list.append(local_pts)
            pairs_list.append(np.stack([src_idx, tgt_idx], axis=-1))
            valid_list.append(valid)

        max_len = max(len(x) for x in pts_list)
        if max_len == 0:
            continue
        coll_pts = np.stack([np.pad(x, [(0, max_len - len(x)), (0, 0)]) for x in pts_list], axis=0)
        coll_pairs = np.stack([np.pad(x, [(0, max_len - len(x)), (0, 0), (0, 0)]) for x in pairs_list], axis=0)
        coll_valid = np.stack([np.pad(x, [(0, max_len - len(x)), (0, 0)]) for x in valid_list], axis=0)

        t_pts = torch.tensor(coll_pts, device=device)
        t_pairs = torch.tensor(coll_pairs, device=device)
        t_valid = torch.tensor(coll_valid, device=device)
        if is_rp:
            scores = net.infer_toponet(img_features[b_idx], t_pts, t_pairs, t_valid, img_masks[b_idx], img_orients[b_idx])
        else:
            scores = net.infer_toponet(img_features[b_idx], t_pts, t_pairs, t_valid)
        scores = torch.where(torch.isnan(scores), -100.0, scores).squeeze(-1).cpu().numpy()

        for bi in range(scores.shape[0]):
            for si in range(scores.shape[1]):
                for pi in range(scores.shape[2]):
                    if not coll_valid[bi, si, pi]:
                        continue
                    su, sv = coll_pairs[bi, si, pi]
                    au, av = idx_maps[bi][int(su)], idx_maps[bi][int(sv)]
                    if au == av:
                        continue
                    key = (min(au, av), max(au, av))
                    edge_sum[key] += float(scores[bi, si, pi])
                    edge_cnt[key] += 1.0

    stage3_probs = {k: edge_sum[k] / edge_cnt[k] for k in edge_sum}
    base_edges = [list(k) for k, p in stage3_probs.items() if p > float(config.TOPO_THRESHOLD)]
    base_arr = np.asarray(base_edges, dtype=np.int64) if base_edges else np.zeros((0, 2), dtype=np.int64)
    return nodes_xy, base_arr, stage3_probs, road_u8, kp_u8


def _prepare_split_cache(
    split_name,
    tile_ids,
    cache_file,
    net,
    config,
    is_rp,
    device,
    patches_per_edge,
    reuse_dir=None,
    max_radius=96.0,
    detour_ratio=3.5,
):
    if cache_file.is_file():
        print(f"[BridgeCache] Loading existing cache for {split_name}: {cache_file}")
        with cache_file.open("rb") as f:
            return pickle.load(f)

    records = {}
    spacenet_dir = SAM_ROAD / "spacenet" / "RGB_1.0_meter"
    reuse_path = Path(reuse_dir) if reuse_dir else None

    for idx, tile_id in enumerate(tile_ids):
        if reuse_path is not None:
            g_file = reuse_path / "graph" / f"{tile_id}.p"
            road_file = reuse_path / "mask" / f"{tile_id}_road.png"
            kp_file = reuse_path / "mask" / f"{tile_id}_itsc.png"
            with g_file.open("rb") as f:
                base_dict = pickle.load(f)
            nodes_xy, base_edges = sat2graph_to_xy(base_dict, img_size=400)
            road_u8 = cv2.imread(str(road_file), cv2.IMREAD_GRAYSCALE)
            kp_u8 = cv2.imread(str(kp_file), cv2.IMREAD_GRAYSCALE)
            stage3_probs = {}
        else:
            img_rgb = read_rgb_img(str(spacenet_dir / f"{tile_id}__rgb.png"))
            nodes_xy, base_edges, stage3_probs, road_u8, kp_u8 = _infer_tile_with_scores(
                net, config, is_rp, img_rgb, device, patches_per_edge
            )

        cand_pairs, cand_feats = extract_gated_bridge_candidates(
            nodes_xy, base_edges, road_u8, kp_u8,
            stage3_probs=stage3_probs, max_radius=max_radius, detour_ratio=detour_ratio,
        )
        gt_path = spacenet_dir / f"{tile_id}__gt_graph.p"
        with gt_path.open("rb") as f:
            gt_dict = pickle.load(f)
        cand_labels = label_bridge_candidates(nodes_xy, cand_pairs, gt_dict, img_size=400)

        records[tile_id] = {
            "nodes_xy": nodes_xy,
            "base_edges": base_edges,
            "cand_pairs": cand_pairs,
            "cand_feats": cand_feats,
            "cand_labels": cand_labels,
            "road_u8": road_u8,
            "kp_u8": kp_u8,
        }
        if (idx + 1) % 100 == 0 or (idx + 1) == len(tile_ids):
            print(f"[BridgeCache] {split_name}: {idx + 1}/{len(tile_ids)} tiles processed")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with cache_file.open("wb") as f:
        pickle.dump(records, f)
    return records


def _score_spacenet_split(records, split, probs_by_tile, tau, out_name):
    out_dir = SAM_ROAD / "save" / out_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "graph").mkdir(parents=True, exist_ok=True)
    (out_dir / "mask").mkdir(parents=True, exist_ok=True)

    added_edges = 0
    for tile_id, rec in records.items():
        probs = probs_by_tile.get(tile_id, np.zeros((0,), dtype=np.float32))
        merged_edges = apply_bridge_closures(rec["base_edges"], rec["cand_pairs"], probs, threshold=tau)
        added_edges += max(0, len(merged_edges) - len(rec["base_edges"]))
        adj = xy_to_sat2graph(rec["nodes_xy"], merged_edges, img_size=400)
        with (out_dir / "graph" / f"{tile_id}.p").open("wb") as f:
            pickle.dump(adj, f)
        cv2.imwrite(str(out_dir / "mask" / f"{tile_id}_road.png"), rec["road_u8"])
        cv2.imwrite(str(out_dir / "mask" / f"{tile_id}_itsc.png"), rec["kp_u8"])

    with tempfile.TemporaryDirectory(prefix="bridge_eval_") as tmp:
        tmp_root = Path(tmp)
        shutil.copytree(CODE_SAM_ROAD / "spacenet_metrics", tmp_root / "spacenet_metrics")
        if split == "validation":
            sn_tmp = tmp_root / "spacenet"
            sn_tmp.mkdir()
            (sn_tmp / "RGB_1.0_meter").symlink_to(SAM_ROAD / "spacenet" / "RGB_1.0_meter", target_is_directory=True)
            (sn_tmp / "processed").symlink_to(SAM_ROAD / "spacenet" / "processed", target_is_directory=True)
            split_data = json.loads((SAM_ROAD / "spacenet" / "data_split.json").read_text())
            (sn_tmp / "data_split.json").write_text(json.dumps({**split_data, "test": split_data["validation"]}))
        else:
            (tmp_root / "spacenet").symlink_to(SAM_ROAD / "spacenet", target_is_directory=True)
        (tmp_root / "save").symlink_to(SAM_ROAD / "save", target_is_directory=True)
        metric_dir = tmp_root / "spacenet_metrics"
        subprocess.run(["bash", "topo.bash", f"save/{out_name}"], cwd=metric_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        subprocess.run(["bash", "apls.bash", f"save/{out_name}"], cwd=metric_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

    topo = json.loads((out_dir / "topo.json").read_text())
    apls = json.loads((out_dir / "results" / "apls.json").read_text())
    return {
        "tau": float(tau),
        "added_edges": int(added_edges),
        "topo_precision": float(topo["mean topo"][1]),
        "topo_recall": float(topo["mean topo"][2]),
        "topo_f1": float(topo["f1"]),
        "apls": float(apls["final_APLS"]),
        "output_dir": str(out_dir),
    }


def _train_model(train_records, val_records, epochs, lr, batch_size, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_tr = [r["cand_feats"] for r in train_records.values() if len(r["cand_feats"])]
    y_tr = [r["cand_labels"] for r in train_records.values() if len(r["cand_labels"])]
    x_all = np.concatenate(x_tr, axis=0)
    y_all = np.concatenate(y_tr, axis=0)

    pos_n = max(float((y_all > 0.5).sum()), 1.0)
    neg_n = max(float((y_all <= 0.5).sum()), 1.0)
    pos_w = min(neg_n / pos_n, 6.0)
    print(f"[BridgeTrain] Samples: {len(y_all)} (pos={int(pos_n)}, neg={int(neg_n)}, pos_weight={pos_w:.2f})")

    ds = TensorDataset(torch.tensor(x_all, dtype=torch.float32), torch.tensor(y_all, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = BridgeClosureNet(in_dim=BRIDGE_FEATURE_DIM).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))

    best_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    for ep in range(epochs):
        model.train()
        tot_loss = 0.0
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * len(by)
        sched.step()

        model.eval()
        val_losses = []
        with torch.inference_mode():
            for r in val_records.values():
                if not len(r["cand_feats"]):
                    continue
                vx = torch.tensor(r["cand_feats"], dtype=torch.float32, device=device)
                vy = torch.tensor(r["cand_labels"], dtype=torch.float32, device=device)
                val_losses.append(float(crit(model(vx), vy).item()))
        v_loss = float(np.mean(val_losses)) if val_losses else 0.0
        if v_loss < best_loss:
            best_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 5 == 0 or ep == 0 or ep + 1 == epochs:
            print(f"  epoch {ep+1:02d}/{epochs} | train_loss={tot_loss/len(y_all):.4f} | val_loss={v_loss:.4f}")

    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.inference_mode()
def _predict_probs(model, records, device):
    probs = {}
    for tile_id, rec in records.items():
        if not len(rec["cand_feats"]):
            probs[tile_id] = np.zeros((0,), dtype=np.float32)
            continue
        x = torch.tensor(rec["cand_feats"], dtype=torch.float32, device=device)
        probs[tile_id] = torch.sigmoid(model(x)).cpu().numpy()
    return probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", required=True)
    parser.add_argument("--base_checkpoint", required=True)
    parser.add_argument("--tag", default="model1_bridge")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--val_reuse_dir", default=None)
    parser.add_argument("--test_reuse_dir", default=None)
    parser.add_argument("--train_patches_per_edge", type=int, default=4)
    parser.add_argument("--eval_patches_per_edge", type=int, default=16)
    parser.add_argument("--max_radius", type=float, default=96.0)
    parser.add_argument("--detour_ratio", type=float, default=3.5)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.chdir(SAM_ROAD)
    net, config, is_rp = _load_base_model(args.base_config, args.base_checkpoint, device)
    train_ids, val_ids, test_ids = spacenet_data_partition()

    cache_root = Path(args.cache_dir) if args.cache_dir else (SAM_ROAD / "save" / f"bridge_cache_{args.tag}")
    train_rec = _prepare_split_cache(
        "train", train_ids, cache_root / "train.pkl", net, config, is_rp, device,
        args.train_patches_per_edge, max_radius=args.max_radius, detour_ratio=args.detour_ratio,
    )
    val_rec = _prepare_split_cache(
        "validation", val_ids, cache_root / "val.pkl", net, config, is_rp, device,
        args.eval_patches_per_edge, reuse_dir=args.val_reuse_dir,
        max_radius=args.max_radius, detour_ratio=args.detour_ratio,
    )
    test_rec = _prepare_split_cache(
        "test", test_ids, cache_root / "test.pkl", net, config, is_rp, device,
        args.eval_patches_per_edge, reuse_dir=args.test_reuse_dir,
        max_radius=args.max_radius, detour_ratio=args.detour_ratio,
    )

    model = _train_model(train_rec, val_rec, args.epochs, args.lr, args.batch_size, args.seed, device)
    ckpt_out = SAM_ROAD / "save" / f"{args.tag}_bridge_net.pt"
    torch.save({"state_dict": model.state_dict(), "args": vars(args)}, ckpt_out)

    val_probs = _predict_probs(model, val_rec, device)
    # Sweep tau strictly on validation using unchanged SpaceNet TOPO/APLS
    best_val = None
    sweep_results = []
    for tau in (1.01, 0.85, 0.75, 0.65, 0.55, 0.45):
        res = _score_spacenet_split(val_rec, "validation", val_probs, tau, f"spacenet_val_{args.tag}_sweep")
        score = 0.5 * res["topo_f1"] + 0.5 * res["apls"]
        res["combined_val_score"] = score
        sweep_results.append(res)
        print(f"[ValSweep] tau={tau:.2f} | added={res['added_edges']:4d} | TOPO_F1={res['topo_f1']:.4f} "
              f"(P={res['topo_precision']:.4f}, R={res['topo_recall']:.4f}) | APLS={res['apls']:.4f}")
        if best_val is None or score > best_val["combined_val_score"]:
            best_val = res

    best_tau = best_val["tau"]
    final_val = _score_spacenet_split(val_rec, "validation", val_probs, best_tau, f"spacenet_val_{args.tag}")
    test_probs = _predict_probs(model, test_rec, device)
    final_test = _score_spacenet_split(test_rec, "test", test_probs, best_tau, f"spacenet_test_{args.tag}")

    summary = {
        "tag": args.tag,
        "selected_tau": best_tau,
        "checkpoint": str(ckpt_out),
        "val_sweep": sweep_results,
        "final_validation": final_val,
        "final_test": final_test,
    }
    summary_path = SAM_ROAD / "save" / f"{args.tag}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
