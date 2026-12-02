#!/bin/bash
# ============================================================
# Plaksha HPC SLURM job script — SAM-Road++ multiscale ablation
# Submit: sbatch scripts/hpc_run_experiment.sh <config_name> <seed>
# Example: sbatch scripts/hpc_run_experiment.sh screen_ms_pair 42
# ============================================================

#SBATCH --job-name=samroad-ms
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/hpc-%x-%j.out
#SBATCH --error=logs/hpc-%x-%j.err

set -euo pipefail

# --- Args ---
CONFIG_NAME="${1:-screen_ms_pair}"   # e.g. screen_ms_pair
SEED="${2:-42}"

# --- Paths ---
HOME_DIR="$HOME/sam_road_project"
SCRATCH="$SCRATCHDIR/$SLURM_JOB_ID"   # or /scratch/$USER/$SLURM_JOB_ID
SCRATCH="${SCRATCH:-/scratch/$USER/$SLURM_JOB_ID}"

echo "========================================"
echo "Job: $SLURM_JOB_ID | GPU: $CUDA_VISIBLE_DEVICES"
echo "Config: $CONFIG_NAME | Seed: $SEED"
echo "Node: $(hostname) | Time: $(date)"
echo "========================================"

# --- Stage dataset to scratch (fast local NVMe) ---
echo "[1/4] Staging data to scratch: $SCRATCH"
mkdir -p "$SCRATCH"
# Only copy what training needs: SpaceNet processed tiles + pretrained checkpoint
rsync -a --info=progress2 \
    "$HOME_DIR/data/spacenet/" \
    "$SCRATCH/data/spacenet/"
cp "$HOME_DIR/sam_road/sam_ckpts/spacenet_vitb_256_e10.ckpt" \
    "$SCRATCH/spacenet_vitb_256_e10.ckpt"
echo "Data staged. Scratch usage: $(du -sh $SCRATCH | cut -f1)"

# --- Activate environment ---
echo "[2/4] Loading environment"
# Option A: use system PyTorch module + venv (recommended)
module load python
source "$HOME/envs/samroad/bin/activate"
# Option B (fallback): use conda
# source "$HOME/anaconda3/bin/activate" && conda activate samroad

echo "Python: $(python3 --version)"
echo "PyTorch: $(python3 -c 'import torch; print(torch.__version__, "CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0))')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# --- Patch config to use scratch data path ---
echo "[3/4] Starting training"
cd "$HOME_DIR/sam_road"

# Build CLI flags from config (config already has all flags, we override data path)
CONFIG_PATH="$HOME_DIR/sam_road/experiments/configs/${CONFIG_NAME}.yaml"

# Check for existing checkpoint to resume from
RESUME_CKPT=""
SAVE_DIR="$HOME_DIR/sam_road/save/experiments/${CONFIG_NAME}"
if ls "$SAVE_DIR"/*/*.ckpt 2>/dev/null | head -1 | grep -q ckpt; then
    RESUME_CKPT=$(ls -t "$SAVE_DIR"/*/*.ckpt 2>/dev/null | head -1)
    echo "Resuming from: $RESUME_CKPT"
fi

# Parse multiscale flags from config name
EXTRA_FLAGS=""
case "$CONFIG_NAME" in
    screen_ms_pair)
        EXTRA_FLAGS="--multiscale_pair --multiscale_fine_stride=4" ;;
    screen_ms_pair_corridor)
        EXTRA_FLAGS="--multiscale_pair --multiscale_fine_stride=4 --multiscale_corridor" ;;
    screen_ms_pair_corridor_ctx)
        EXTRA_FLAGS="--multiscale_pair --multiscale_fine_stride=4 --multiscale_corridor --endpoint_context" ;;
    screen_ms_vit_mid)
        EXTRA_FLAGS="--multiscale_pair --multiscale_fine_stride=4 --vit_mid_block=5" ;;
esac

RESUME_FLAG=""
[ -n "$RESUME_CKPT" ] && RESUME_FLAG="--resume=$RESUME_CKPT"

env WANDB_MODE=offline python3 train.py \
    --config "$CONFIG_PATH" \
    --seed "$SEED" \
    --precision=16 \
    $EXTRA_FLAGS \
    $RESUME_FLAG \
    2>&1 | tee "$HOME_DIR/sam_road/save/experiment_logs/hpc_${CONFIG_NAME}_seed${SEED}.log"

TRAIN_EXIT=${PIPESTATUS[0]}
echo "Training exit code: $TRAIN_EXIT"

# --- Copy final checkpoint back (scratch is not persistent!) ---
echo "[4/4] Copying results back to home"
mkdir -p "$HOME_DIR/sam_road/save/experiments/${CONFIG_NAME}"
rsync -a "$HOME_DIR/sam_road/save/experiments/${CONFIG_NAME}/" \
         "$HOME_DIR/sam_road/save/experiments/${CONFIG_NAME}/"
# (checkpoints already written to home via SAVE_DIR in config — just verify)
echo "Checkpoints in home:"
ls -lh "$HOME_DIR/sam_road/save/experiments/${CONFIG_NAME}/"*/*.ckpt 2>/dev/null || echo "None found"

# --- Cleanup scratch ---
rm -rf "$SCRATCH"
echo "Scratch cleaned. Job done: $(date)"
exit $TRAIN_EXIT
