#!/bin/bash
#SBATCH --job-name=samroad-exp5
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/exp5-%j.out
#SBATCH --error=logs/exp5-%j.err

set -euo pipefail
echo "=== Exp 5: screen_ms_hybrid_cldice | Job $SLURM_JOB_ID | $(hostname) | $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ── 1. Isolated per-job workdir on scratch ────────────────────────────────────
SCRATCH=/scratch/$USER/$SLURM_JOB_ID
WORKDIR="$SCRATCH/sam_road"
mkdir -p "$WORKDIR"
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
LATEST=$(ls -t save/experiments/screen_ms_hybrid_cldice/*/*.ckpt 2>/dev/null | head -1 || true)
[ -n "$LATEST" ] && RESUME="--resume=$LATEST" && echo "Resuming from: $LATEST"

echo "[2/3] Starting training (data_worker_num=4, save_top_k=1)..."
env WANDB_MODE=offline python3 train.py \
    --config experiments/configs/screen_ms_hybrid_cldice.yaml \
    --seed 42 \
    --precision=16 \
    --data_worker_num=4 \
    --save_top_k=1 \
    $RESUME \
    2>&1 | tee save/experiment_logs/hpc_exp5_seed42.log
TRAIN_EXIT=${PIPESTATUS[0]}

# ── 3. Cleanup scratch (checkpoints are already in ~/sam_road_project/sam_road/save) ─
cd ~
rm -rf "$SCRATCH"
echo "[3/3] Scratch cleaned. Checkpoints saved to: ~/sam_road_project/sam_road/save/experiments/screen_ms_hybrid_cldice/"
echo "=== Exp 5 done (exit $TRAIN_EXIT): $(date) ==="
exit $TRAIN_EXIT
