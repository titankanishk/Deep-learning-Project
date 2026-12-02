#!/usr/bin/env bash
# ==============================================================================
# Autonomous Pipeline: SAM-Road++ Fine-Tuning & Evaluation on SpaceNet 3
# Starting Point: checkpoints/spacenet_vitb_256_e10.ckpt
# Enhancements: Node-Guided Resampling + Extended-Line Corridor Topology
# ==============================================================================
set -euo pipefail

WORKSPACE_DIR="/home/titankanishk/plaksha/2026_monsoon_semester/Deep_Learning/Project"
SAM_ROAD_DIR="${WORKSPACE_DIR}/sam_road"
CONFIG_REL="config/toponet_vitb_256_spacenet_roadplus.yaml"
OUTPUT_DIR_NAME="spacenet_roadplus_eval"
LOG_DIR="${SAM_ROAD_DIR}/save"
mkdir -p "${LOG_DIR}"

TRAIN_LOG="${LOG_DIR}/roadplus_pipeline.log"
exec > >(tee -a "${TRAIN_LOG}") 2>&1

echo "===================================================================="
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting SAM-Road++ Pipeline"
echo "Working directory: ${SAM_ROAD_DIR}"
echo "Configuration: ${CONFIG_REL}"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader)"
echo "===================================================================="

cd "${SAM_ROAD_DIR}"

# ------------------------------------------------------------------------------
# Phase 1: Fast Dev Sanity Check & Resume Detection
# ------------------------------------------------------------------------------
CKPT_DIR="${SAM_ROAD_DIR}/save/spacenet_roadplus_checkpoints"
RESUME_CKPT=$(ls -t "${CKPT_DIR}"/*.ckpt 2>/dev/null | head -n 1 || true)
RESUME_FLAG=""

if [ -n "${RESUME_CKPT}" ] && [ -f "${RESUME_CKPT}" ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Found existing checkpoint: ${RESUME_CKPT}"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Will resume training from this checkpoint (skipping dev check)."
    RESUME_FLAG="--resume=${RESUME_CKPT}"
else
    echo ""
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Step 1/3: Running Fast Dev Sanity Check ==="
    WANDB_MODE=offline python3 train.py --config="${CONFIG_REL}" --fast_dev_run --precision=16-mixed
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Fast dev check PASSED successfully!"
fi

# ------------------------------------------------------------------------------
# Phase 2: Full Fine-Tuning Training
# ------------------------------------------------------------------------------
echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Step 2/3: Launching Full Training Run ==="
WANDB_MODE=offline python3 train.py --config="${CONFIG_REL}" --precision=16-mixed ${RESUME_FLAG}

# Discover latest checkpoint
CKPT_DIR="${SAM_ROAD_DIR}/save/spacenet_roadplus_checkpoints"
LATEST_CKPT=$(ls -t "${CKPT_DIR}"/*.ckpt 2>/dev/null | head -n 1)

if [ -z "${LATEST_CKPT}" ] || [ ! -f "${LATEST_CKPT}" ]; then
    echo "ERROR: No trained checkpoint found in ${CKPT_DIR}!"
    exit 1
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Training complete! Latest checkpoint: ${LATEST_CKPT}"

# Copy to canonical checkpoints directory
CANONICAL_CKPT="${WORKSPACE_DIR}/checkpoints/spacenet_vitb_256_roadplus_latest.ckpt"
cp "${LATEST_CKPT}" "${CANONICAL_CKPT}"
echo "Archived checkpoint to: ${CANONICAL_CKPT}"

# ------------------------------------------------------------------------------
# Phase 3: Step 4 - Inference on 382 Test Tiles & Metric Evaluation
# ------------------------------------------------------------------------------
echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Step 3/3: Running Inference & Metric Evaluation ==="
python3 inferencer.py \
    --config="${CONFIG_REL}" \
    --checkpoint="${CANONICAL_CKPT}" \
    --output_dir="${OUTPUT_DIR_NAME}"

# Run TOPO Evaluation
echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Calculating TOPO Graph Metrics..."
cd "${SAM_ROAD_DIR}/spacenet_metrics"
bash topo.bash "save/${OUTPUT_DIR_NAME}"

# Run APLS Evaluation
echo ""
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Calculating APLS Metrics..."
bash apls.bash "save/${OUTPUT_DIR_NAME}"

cd "${SAM_ROAD_DIR}"

# ------------------------------------------------------------------------------
# Summary Comparison Report
# ------------------------------------------------------------------------------
SUMMARY_FILE="${SAM_ROAD_DIR}/save/spacenet_roadplus_benchmark_summary.txt"
TOPO_JSON="${SAM_ROAD_DIR}/save/${OUTPUT_DIR_NAME}/topo.json"
APLS_JSON="${SAM_ROAD_DIR}/save/${OUTPUT_DIR_NAME}/results/apls.json"

python3 -c "
import json

topo_f1 = 'N/A'
topo_p = 'N/A'
topo_r = 'N/A'
apls = 'N/A'

try:
    with open('${TOPO_JSON}') as f:
        data = json.load(f)
        topo_f1 = f\"{data.get('f1', 0)*100:.2f}%\"
        mean_topo = data.get('mean topo', [0, 0, 0])
        topo_p = f\"{mean_topo[1]*100:.2f}%\"
        topo_r = f\"{mean_topo[2]*100:.2f}%\"
except Exception as e:
    pass

try:
    with open('${APLS_JSON}') as f:
        data = json.load(f)
        apls = f\"{data.get('final_APLS', 0)*100:.2f}%\"
except Exception as e:
    pass

summary = f'''
====================================================================
           SPACENET BENCHMARK: SAM-ROAD++ VS BASELINE
====================================================================
Metric          | Baseline Checkpoint | SAM-Road++ (Our Model)
--------------------------------------------------------------------
TOPO F1         | 80.11%              | {topo_f1}
TOPO Precision  | 92.88%              | {topo_p}
TOPO Recall     | 70.42%              | {topo_r}
APLS            | 70.85%              | {apls}
====================================================================
'''
print(summary)
with open('${SUMMARY_FILE}', 'w') as f:
    f.write(summary)
"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Pipeline finished successfully! Summary written to: ${SUMMARY_FILE}"
