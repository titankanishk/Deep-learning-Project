#!/usr/bin/env python3
"""
Full SpaceNet 3 Manifest Builder
Aligns full SpaceNet 3 PS-RGB imagery and road GeoJSON annotations with the
official SAM-Road benchmark split (train: 2040, val: 127, test: 382).
Public test imagery (unlabelled) is tracked in a separate section and never used for local benchmark scoring.
"""

import os
import json
import glob

def build_manifest(project_root):
    data_root = os.path.join(project_root, "data", "SpaceNet3_Roads")
    split_file = os.path.join(project_root, "sam_road", "spacenet", "data_split.json")

    with open(split_file, "r") as f:
        official_splits = json.load(f)

    manifest = {
        "metadata": {
            "dataset": "SpaceNet 3 Roads",
            "source": "SpaceNet AWS Official Archives",
            "benchmark": "SAM-Road (CVPRW 2024) / RNGDet++ (RA-L 2023) Official Split",
            "tile_counts": {
                "train": len(official_splits["train"]),
                "validation": len(official_splits["validation"]),
                "test": len(official_splits["test"]),
                "total_benchmark": len(official_splits["train"]) + len(official_splits["validation"]) + len(official_splits["test"])
            }
        },
        "benchmark_splits": {
            "train": [],
            "validation": [],
            "test": []
        },
        "public_test_unlabelled": []
    }

    train_root = os.path.join(data_root, "train")
    road_labels_root = os.path.join(data_root, "road_labels")

    for split_name in ["train", "validation", "test"]:
        tile_ids = official_splits[split_name]
        for tile_id in tile_ids:
            # tile_id format: AOI_2_Vegas_505
            aoi, img_num = tile_id.rsplit("_", 1)
            
            # Paths to raw files
            ps_rgb_tif = os.path.join(train_root, aoi, "PS-RGB", f"SN3_roads_train_{aoi}_PS-RGB_img{img_num}.tif")
            geojson_roads = os.path.join(train_root, aoi, "geojson_roads", f"SN3_roads_train_{aoi}_geojson_roads_img{img_num}.geojson")
            geojson_speed = os.path.join(road_labels_root, aoi, "geojson_roads_speed", f"SN3_roads_train_{aoi}_geojson_roads_speed_img{img_num}.geojson")

            if not os.path.exists(ps_rgb_tif):
                raise FileNotFoundError(f"Missing PS-RGB TIF: {ps_rgb_tif}")
            if not os.path.exists(geojson_roads):
                raise FileNotFoundError(f"Missing GeoJSON: {geojson_roads}")

            manifest["benchmark_splits"][split_name].append({
                "tile_id": tile_id,
                "aoi": aoi,
                "img_id": f"img{img_num}",
                "ps_rgb_tif": ps_rgb_tif,
                "geojson_roads": geojson_roads,
                "geojson_speed": geojson_speed if os.path.exists(geojson_speed) else None
            })

    # Record unlabelled public test imagery separately
    test_root = os.path.join(data_root, "test")
    if os.path.exists(test_root):
        pub_tifs = sorted(glob.glob(os.path.join(test_root, "AOI_*", "*RGB*", "*.tif")))
        for pub_tif in pub_tifs:
            fname = os.path.basename(pub_tif)
            manifest["public_test_unlabelled"].append({
                "filename": fname,
                "ps_rgb_tif": pub_tif,
                "has_labels": False
            })

    manifest["metadata"]["public_test_unlabelled_count"] = len(manifest["public_test_unlabelled"])

    out_path = os.path.join(project_root, "data", "spacenet_full_manifest.json")
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Manifest written successfully to: {out_path}")
    print(f"  Benchmark Train Tiles: {len(manifest['benchmark_splits']['train'])}")
    print(f"  Benchmark Val Tiles:   {len(manifest['benchmark_splits']['validation'])}")
    print(f"  Benchmark Test Tiles:  {len(manifest['benchmark_splits']['test'])}")
    print(f"  Public Test (Unlabelled, Quarantined): {len(manifest['public_test_unlabelled'])}")

if __name__ == "__main__":
    project_root = "/home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project"
    build_manifest(project_root)
