# Data Directory & Benchmark Management

This directory contains raw satellite imagery, canonical benchmark datasets, annotation GeoJSONs, and benchmark manifests.

---

## 1. Directory Structure

```text
data/
├── README.md                      # This documentation file
├── spacenet_full_manifest.json    # Complete benchmark manifest aligning images, GeoJSONs, and splits
├── spacenet -> ../sam_road/spacenet # Unified symlink to canonical benchmark representation
├── SpaceNet3_Roads/               # Raw official SpaceNet 3 dataset archives and extractions
│   ├── _archives/                 # Downloaded official .tar.gz archives (AWS SpaceNet repository)
│   ├── train/                     # Raw training imagery & road GeoJSONs (2,780 tiles total)
│   │   ├── AOI_2_Vegas/           # Las Vegas, NV (PS-RGB 1300x1300 GeoTIFFs + geojson_roads)
│   │   ├── AOI_3_Paris/           # Paris, France
│   │   ├── AOI_4_Shanghai/        # Shanghai, China
│   │   └── AOI_5_Khartoum/        # Khartoum, Sudan
│   ├── road_labels/               # Road speed attribute GeoJSON annotations
│   └── test/                      # Quarantined official public test imagery (Unlabelled)
└── deepglobe_roads/               # DeepGlobe satellite road dataset (raster segmentation)
```

---

## 2. Benchmark Split & Manifest (`spacenet_full_manifest.json`)

The SpaceNet 3 benchmark follows the official partition established by RNGDet++ (RA-L 2023) and adopted by SAM-Road (CVPRW 2024):
- **Total Valid Benchmark Tiles:** 2,549 tiles (excluding invalid or blank tiles from the 2,780 raw chips)
- **Train Split:** 2,040 tiles
- **Validation Split:** 127 tiles
- **Test Split:** 382 tiles
- **Public Test Set (Quarantined):** 928 tiles (strictly unlabelled, never scored locally)

Each entry in `spacenet_full_manifest.json` provides:
```json
{
  "tile_id": "AOI_2_Vegas_505",
  "aoi": "AOI_2_Vegas",
  "img_id": "img505",
  "ps_rgb_tif": "data/SpaceNet3_Roads/train/AOI_2_Vegas/PS-RGB/SN3_roads_train_AOI_2_Vegas_PS-RGB_img505.tif",
  "geojson_roads": "data/SpaceNet3_Roads/train/AOI_2_Vegas/geojson_roads/SN3_roads_train_AOI_2_Vegas_geojson_roads_img505.geojson",
  "geojson_speed": "data/SpaceNet3_Roads/road_labels/AOI_2_Vegas/geojson_roads_speed/SN3_roads_train_AOI_2_Vegas_geojson_roads_speed_img505.geojson"
}
```

---

## 3. Canonical Representation (`sam_road/spacenet/`)

To guarantee strict coordinate parity with published benchmark results, imagery and vector graphs are standardized to $1.0\text{ m/pixel}$ resolution ($400 \times 400\text{ px}$ image dimension):
1. **`RGB_1.0_meter/{tile_id}__rgb.png`:** Standard $400 \times 400$ 3-channel RGB imagery.
2. **`RGB_1.0_meter/{tile_id}__gt_graph.p`:** Serialized Python pickle dictionary containing the ground-truth adjacency list `{ (r, c): [(r_neighbor, c_neighbor), ...] }` in image coordinates.
3. **`processed/road_mask_{tile_id}.png`:** Binary road centerline mask ($w = 3\text{ px}$).
4. **`processed/keypoint_mask_{tile_id}.png`:** Binary intersection/keypoint mask ($r = 3\text{ px}$, nodes with degree $\neq 2$).

---

## 4. Public Test Imagery Quarantine

> [!IMPORTANT]
> The directory `SpaceNet3_Roads/test/` contains 928 images from the original SpaceNet competition test set. Because this test set was designed for blind evaluation on the TopCoder platform, ground-truth labels were **never publicly released**.
> These images are **quarantined** and excluded from all benchmark training, validation, and local metric scoring. The official benchmark evaluation is conducted exclusively on the 382 designated test tiles from the training archives.

---

## 5. Decommissioning Notice

The initial 40-tile sample directory (`data/SpaceNet_Roads_Sample/`) was safely deleted after verifying that all 2,549 full-SpaceNet benchmark tiles and masks were generated, validated, and loaded cleanly.
