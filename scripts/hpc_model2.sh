#!/bin/bash
#SBATCH --job-name=samroad-model2
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/model2-%j.out
#SBATCH --error=logs/model2-%j.err

set -euo pipefail
echo "=== Model 2 (Asymmetric Head-Decoupled SAM-Road++) | Job $SLURM_JOB_ID | $(hostname) | $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

PROJ_HOME="${PROJ_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_HOME="${DATA_HOME:-$HOME/sam_road_project}"

# Ensure large gitignored datasets/checkpoints in DATA_HOME are visible from PROJ_HOME if missing
if [ ! -e "$PROJ_HOME/sam_road/spacenet" ] && [ -e "$DATA_HOME/sam_road/spacenet" ]; then
    ln -sfn "$DATA_HOME/sam_road/spacenet" "$PROJ_HOME/sam_road/spacenet"
fi
if [ ! -e "$PROJ_HOME/sam_road/sam_ckpts" ] && [ -e "$DATA_HOME/sam_road/sam_ckpts" ]; then
    ln -sfn "$DATA_HOME/sam_road/sam_ckpts" "$PROJ_HOME/sam_road/sam_ckpts"
fi
if [ ! -e "$PROJ_HOME/checkpoints" ] && [ -e "$DATA_HOME/checkpoints" ]; then
    ln -sfn "$DATA_HOME/checkpoints" "$PROJ_HOME/checkpoints"
fi

echo "PROJ_HOME=$PROJ_HOME | DATA_HOME=$DATA_HOME"
[ -f "$PROJ_HOME/sam_road/experiments/configs/model2_decoupled_head.yaml" ] || {
    echo "ERROR: Missing $PROJ_HOME/sam_road/experiments/configs/model2_decoupled_head.yaml"
    exit 1
}

SCRATCH="/scratch/$USER/$SLURM_JOB_ID"
WORKDIR="$SCRATCH/sam_road"
mkdir -p "$WORKDIR" "$PROJ_HOME/sam_road/save/experiment_logs" "$PROJ_HOME/logs"

echo "[1/5] Staging SpaceNet to NVMe scratch ($WORKDIR/spacenet)..."
cp -rL "$PROJ_HOME/sam_road/spacenet" "$WORKDIR/spacenet"
for item in "$PROJ_HOME/sam_road/"*; do
    base=$(basename "$item")
    [ "$base" = "spacenet" ] && continue
    ln -s "$item" "$WORKDIR/$base"
done
echo "Done. $(du -sh "$WORKDIR/spacenet" | cut -f1) staged."

module purge
module load python
source ~/envs/samroad/bin/activate
export PYTHONPATH="$PROJ_HOME/extensions:${PYTHONPATH:-}"
cd "$WORKDIR"

FORCE_RETRAIN="${FORCE_RETRAIN:-0}"
EXISTING_CKPT=$(ls -t save/experiments/model2_decoupled_head/*/latest-epoch=4-*.ckpt \
                    save/experiments/model2_decoupled_head/*/last.ckpt 2>/dev/null | head -1 || true)

if [ -n "$EXISTING_CKPT" ] && [ "$FORCE_RETRAIN" != "1" ]; then
    echo "[2/5] Found existing completed Model 2 checkpoint: $EXISTING_CKPT (set FORCE_RETRAIN=1 to retrain)."
else
    echo "[2/5] Training Model 2 (5 epochs, save_last_only, fp16)..."
    env WANDB_MODE=offline python3 train.py \
        --config experiments/configs/model2_decoupled_head.yaml \
        --seed 42 \
        --precision=16 \
        --data_worker_num=4 \
        --save_last_only \
        2>&1 | tee save/experiment_logs/hpc_model2_seed42.log
fi

LATEST_CKPT=$(ls -t save/experiments/model2_decoupled_head/*/latest-epoch=4-*.ckpt \
                  save/experiments/model2_decoupled_head/*/last.ckpt \
                  save/experiments/model2_decoupled_head/*/*.ckpt 2>/dev/null | head -1 || true)
if [ -z "$LATEST_CKPT" ]; then
    echo "ERROR: No Model 2 checkpoint found after training step."
    exit 1
fi
LATEST_CKPT=$(readlink -f "$LATEST_CKPT")
RUN_ID=$(basename "$(dirname "$LATEST_CKPT")")
CFG_PATH="$PROJ_HOME/sam_road/experiments/${RUN_ID}.yaml"
echo "Trained Model 2 RUN_ID=$RUN_ID | CKPT=$LATEST_CKPT"

echo "[3/5] Evaluating Model 2 on SpaceNet Validation (127 tiles)..."
python3 "$PROJ_HOME/scripts/evaluate_spacenet.py" \
    --config "$CFG_PATH" \
    --checkpoint "$LATEST_CKPT" \
    --run_id "$RUN_ID" \
    --split validation

echo "[4/5] Evaluating Model 2 on SpaceNet Held-Out Test (382 tiles)..."
python3 "$PROJ_HOME/scripts/evaluate_spacenet.py" \
    --config "$CFG_PATH" \
    --checkpoint "$LATEST_CKPT" \
    --run_id "$RUN_ID" \
    --split test

echo "[5/5] Evaluating Model 2 Zero-Shot on DeepGlobe..."
DG_DATA=""
for cand in "$PROJ_HOME/data/deepglobe_roads/datasetdg/ROAD/eval" "$DATA_HOME/data/deepglobe_roads/datasetdg/ROAD/eval"; do
    if [ -d "$cand/images" ]; then
        DG_DATA="$cand"
        break
    fi
done
if [ -n "$DG_DATA" ]; then
    python3 "$PROJ_HOME/scripts/evaluate_deepglobe.py" \
        --config "$CFG_PATH" \
        --checkpoint "$LATEST_CKPT" \
        --run_id "$RUN_ID" \
        --data_dir "$DG_DATA" \
        --output_dir "$PROJ_HOME/sam_road/save/deepglobe_${RUN_ID}"
else
    echo "DeepGlobe eval images not found under $PROJ_HOME or $DATA_HOME; skipping DeepGlobe step cleanly."
fi

cd ~
rm -rf "$SCRATCH"
echo "=== Model 2 pipeline complete for RUN_ID=$RUN_ID: $(date) ==="
