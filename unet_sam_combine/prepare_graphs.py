"""
prepare_graphs.py
=================
Offline preprocessing script to extract and cache arc-length resampled
control-point graphs and topology targets from DeepGlobe road masks.

Saves:
    ./deep_globe/cached_graphs/<id>_graph.npz

Usage:
    # Quick dry-run on 10 samples:
    python prepare_graphs.py --max_samples 10

    # Full dataset preparation (multi-threaded):
    python prepare_graphs.py --num_workers 8
"""

import argparse
import glob
import os
import os.path as osp
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from PIL import Image
from tqdm import tqdm

from graph_utils import (
    binarize_mask,
    extract_road_graph_from_mask,
)


def process_single_mask(mask_path, out_dir, step_px=24.0, max_radius=80.0):
    """
    Processes one mask file and saves the extracted graph targets as .npz.
    """
    stem = osp.basename(mask_path).replace('_mask.png', '')
    out_file = osp.join(out_dir, f"{stem}_graph.npz")

    # If already exists and valid, skip
    if osp.exists(out_file):
        try:
            with np.load(out_file) as data:
                _ = data['vertices']
            return stem, True, "Already cached"
        except Exception:
            pass

    try:
        mask_img = np.array(Image.open(mask_path).convert('RGB'))
        bin_mask = binarize_mask(mask_img, threshold=127)

        graph_data = extract_road_graph_from_mask(
            bin_mask=bin_mask,
            step_px=step_px,
            max_radius=max_radius
        )

        np.savez_compressed(
            out_file,
            vertices=graph_data['vertices'],
            edges=graph_data['edges'],
            candidate_pairs=graph_data['candidate_pairs'],
            pair_labels=graph_data['pair_labels'],
        )
        return stem, True, f"Vertices: {len(graph_data['vertices'])}, Edges: {len(graph_data['edges'])}"
    except Exception as e:
        return stem, False, str(e)


def main():
    parser = argparse.ArgumentParser(description="Precompute resampled road graphs for DeepGlobe")
    parser.add_argument("--data_dir", default="./deep_globe", type=str,
                        help="Path to deep_globe directory")
    parser.add_argument("--out_dir", default="./deep_globe/cached_graphs", type=str,
                        help="Directory to save cached graph .npz files")
    parser.add_argument("--step_px", default=24.0, type=float,
                        help="Arc-length resampling step size in pixels")
    parser.add_argument("--max_radius", default=80.0, type=float,
                        help="Neighbor search radius R for candidate connection edges")
    parser.add_argument("--num_workers", default=4, type=int,
                        help="Number of parallel worker processes")
    parser.add_argument("--max_samples", default=-1, type=int,
                        help="Maximum samples to process (-1 for all)")
    args = parser.parse_args()

    # Auto-resolve path if running from within 'unet_sam_combine'
    if not osp.exists(args.data_dir) and osp.exists(osp.join("..", args.data_dir)):
        args.data_dir = osp.join("..", args.data_dir)
    if not osp.exists(args.out_dir) and osp.exists(osp.join("..", args.out_dir)):
        args.out_dir = osp.join("..", args.out_dir)
    elif not osp.exists(osp.dirname(args.out_dir)) and osp.exists(osp.join("..", osp.dirname(args.out_dir))):
        args.out_dir = osp.join("..", args.out_dir)

    train_dir = osp.join(args.data_dir, "train")
    mask_pattern = osp.join(train_dir, "*_mask.png")
    mask_files = sorted(glob.glob(mask_pattern))

    if len(mask_files) == 0:
        raise FileNotFoundError(f"No *_mask.png files found in {train_dir}")

    if args.max_samples > 0:
        mask_files = mask_files[:args.max_samples]

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[prepare_graphs] Found {len(mask_files)} masks to process. Output directory: {args.out_dir}")

    success_count = 0
    failure_count = 0

    if args.num_workers <= 1:
        for p in tqdm(mask_files, desc="Caching graphs"):
            stem, ok, msg = process_single_mask(p, args.out_dir, args.step_px, args.max_radius)
            if ok:
                success_count += 1
            else:
                failure_count += 1
                print(f"[Error] {stem}: {msg}")
    else:
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            futures = {
                executor.submit(
                    process_single_mask, p, args.out_dir, args.step_px, args.max_radius
                ): p
                for p in mask_files
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Caching graphs"):
                stem, ok, msg = fut.result()
                if ok:
                    success_count += 1
                else:
                    failure_count += 1
                    print(f"[Error] {stem}: {msg}")

    print(f"\n[prepare_graphs] Completed! Successfully processed: {success_count}, Failures: {failure_count}")


if __name__ == "__main__":
    main()
