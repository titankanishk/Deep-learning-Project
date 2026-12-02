#!/bin/bash
# ============================================================
# Run this ONCE on the HPC login node after SSH-ing in.
# Sets up the Python environment for SAM-Road++ training.
# Usage: bash hpc_setup.sh
# ============================================================

set -euo pipefail

echo "=== Plaksha HPC Setup for SAM-Road++ ==="
echo "Node: $(hostname) | Date: $(date)"

# 1. Create project directory structure
mkdir -p ~/sam_road_project/sam_road/save/{experiments,experiment_logs}
mkdir -p ~/sam_road_project/sam_road/sam_ckpts
mkdir -p ~/logs

echo "[1/4] Creating Python venv with system PyTorch..."
module load python
python3 -m venv --system-site-packages ~/envs/samroad
source ~/envs/samroad/bin/activate

# Verify PyTorch is available via system-site-packages
python3 -c "import torch; print('PyTorch:', torch.__version__)" 2>/dev/null \
    && echo "System PyTorch found via venv" \
    || echo "WARNING: PyTorch not found in system modules — may need conda"

# Install extra packages not in system PyTorch
pip install --upgrade pip --quiet
pip install \
    lightning==2.* \
    rtree \
    networkx \
    scikit-image \
    scikit-learn \
    pyproj \
    shapely \
    geopandas \
    omegaconf \
    einops \
    timm \
    --quiet

echo "[2/4] Verifying install..."
python3 -c "import lightning, torch, networkx, rtree; print('All imports OK')"

echo ""
echo "=== Setup complete! ==="
echo ""
echo "Next steps:"
echo "  1. Transfer code:    rsync -avP /path/to/Project/ $(whoami)@10.1.45.201:~/sam_road_project/"
echo "  2. Transfer dataset: rsync -avP /path/to/data/spacenet/ $(whoami)@10.1.45.201:~/sam_road_project/data/spacenet/"
echo "  3. Submit job:       cd ~/sam_road_project && mkdir -p logs && sbatch scripts/hpc_run_experiment.sh screen_ms_pair 42"
