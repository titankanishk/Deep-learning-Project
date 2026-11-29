#!/bin/bash
#SBATCH --job-name=samroad-exp6
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/exp6-%j.out
#SBATCH --error=logs/exp6-%j.err

set -euo pipefail
echo "=== Exp 6: screen_ms_exp6 | Job $SLURM_JOB_ID | $(hostname) | $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ── 1. Isolated per-job workdir on scratch ────────────────────────────────────
SCRATCH=/scratch/$USER/$SLURM_JOB_ID
WORKDIR="$SCRATCH/sam_road"
mkdir -p "$WORKDIR" ~/sam_road_project/sam_road/save/experiment_logs
echo "[1/3] Staging dataset to scratch ($WORKDIR/spacenet)..."
cp -r ~/sam_road_project/sam_road/spacenet "$WORKDIR/spacenet"

for item in ~/sam_road_project/sam_road/*; do
    base=$(basename "$item")
    [ "$base" = "spacenet" ] && continue
    ln -s "$item" "$WORKDIR/$base"
done
echo "Done. $(du -sh $WORKDIR/spacenet | cut -f1) staged in $WORKDIR."

# ── 2. Activate env and train ─────────────────────────────────────────────────
module purge
module load python
source ~/envs/samroad/bin/activate
cd "$WORKDIR"

RESUME=""
LATEST=$(ls -t save/experiments/screen_ms_exp6/*/*.ckpt 2>/dev/null | head -1 || true)
[ -n "$LATEST" ] && RESUME="--resume=$LATEST" && echo "Resuming from: $LATEST"

echo "[2/3] Starting training (data_worker_num=4, save_last_only, precision=16)..."
env WANDB_MODE=offline python3 train.py \
    --config experiments/configs/screen_ms_exp6.yaml \
    --seed 42 \
    --precision=16 \
    --data_worker_num=4 \
    --save_last_only \
    $RESUME \
    2>&1 | tee save/experiment_logs/hpc_exp6_seed42.log
TRAIN_EXIT=${PIPESTATUS[0]}

# ── 3. Cleanup scratch (checkpoints are already in ~/sam_road_project/sam_road/save) ─
cd ~
rm -rf "$SCRATCH"
echo "[3/3] Scratch cleaned. Checkpoints saved to: ~/sam_road_project/sam_road/save/experiments/screen_ms_exp6/"
echo "=== Exp 6 done (exit $TRAIN_EXIT): $(date) ==="
exit $TRAIN_EXIT
