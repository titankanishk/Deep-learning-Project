# Operational & Data Preparation Scripts

This directory contains standalone scripts for data downloading, archive extraction, checksum verification, and manifest building.

---

## 1. Script Inventory

| Script | Type | Description |
| :--- | :--- | :--- |
| `train_and_eval_roadplus.sh` | Bash | Autonomous end-to-end pipeline: executes dry-run validation, fine-tunes SAM-Road++ on SpaceNet from `checkpoints/spacenet_vitb_256_e10.ckpt`, runs inference on all 382 test tiles, and computes APLS and TOPO metrics. |
| `download_spacenet3_roads.sh` | Bash | Downloads all 12 official SpaceNet 3 tarballs (~70 GB total) directly from AWS S3 with automatic resumption and retry logic. |
| `extract_spacenet3_roads.sh` | Bash | Verifies exact byte counts and gzip streams for all 12 downloaded archives before extracting them into `data/SpaceNet3_Roads/`. |
| `create_manifest.py` | Python | Ingests the official SAMRoad split and generates `data/spacenet_full_manifest.json`, pairing every raw image with its GeoJSON and quarantining public test data. |
| `download_spacenet.py` | Python | Legacy helper for downloading small exploratory samples from AWS S3. |
| `download_deepglobe.py` | Python | Helper script for downloading and extracting the DeepGlobe road extraction dataset. |

---

## 2. Usage Examples

### Rebuilding the Full Benchmark Manifest
```bash
python3 scripts/create_manifest.py
```
Outputs `data/spacenet_full_manifest.json` indexing:
- 2,040 training tiles
- 127 validation tiles
- 382 test tiles
- 928 quarantined unlabelled public test chips

### Re-verifying SpaceNet 3 Archives
```bash
bash scripts/extract_spacenet3_roads.sh
```
Checks SHA/byte integrity of all archives in `data/SpaceNet3_Roads/_archives/` and extracts imagery into `train/`, `road_labels/`, and `test/`.
