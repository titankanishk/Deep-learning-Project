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

PROJ_HOME="${PROJ_HOME:-$HOME/sam_road_project}"
SCRATCH="/scratch/$USER/$SLURM_JOB_ID"
WORKDIR="$SCRATCH/sam_road"
mkdir -p "$WORKDIR" "$PROJ_HOME/sam_road/save/experiment_logs" logs

echo "[1/5] Staging SpaceNet to NVMe scratch ($WORKDIR/spacenet)..."
cp -r "$PROJ_HOME/sam_road/spacenet" "$WORKDIR/spacenet"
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

echo "[2/5] Training Model 2 (5 epochs, save_last_only, fp16)..."
env WANDB_MODE=offline python3 train.py \
    --config experiments/configs/model2_decoupled_head.yaml \
    --seed 42 \
    --precision=16 \
    --data_worker_num=4 \
    --save_last_only \
    2>&1 | tee save/experiment_logs/hpc_model2_seed42.log

LATEST_CKPT=$(ls -t save/experiments/model2_decoupled_head/*/last.ckpt 2>/dev/null | head -1 || ls -t save/experiments/model2_decoupled_head/*/*.ckpt | head -1)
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

echo "[5/5] Evaluating Model 2 Zero-Shot on DeepGlobe (1,226 images)..."
python3 "$PROJ_HOME/scripts/evaluate_deepglobe.py" \
    --config "$CFG_PATH" \
    --checkpoint "$LATEST_CKPT" \
    --run_id "$RUN_ID" \
    --output_dir "$PROJ_HOME/sam_road/save/deepglobe_${RUN_ID}"

cd ~
rm -rf "$SCRATCH"
echo "=== Model 2 pipeline complete for RUN_ID=$RUN_ID: $(date) ==="
