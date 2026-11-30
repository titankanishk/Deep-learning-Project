#!/bin/bash
#SBATCH --job-name=samroad-model1
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/model1-%j.out
#SBATCH --error=logs/model1-%j.err

set -euo pipefail
echo "=== Model 1 (BridgeClosureNet Stage-4 Refiner) | Job $SLURM_JOB_ID | $(hostname) | $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

PROJ_HOME="${PROJ_HOME:-$HOME/sam_road_project}"
BASE_RUN_ID="${BASE_RUN_ID:-93aafa0ec98e}"
BASE_CFG="${BASE_CFG:-$PROJ_HOME/sam_road/experiments/${BASE_RUN_ID}.yaml}"
BASE_CKPT="${BASE_CKPT:-$(ls -t "$PROJ_HOME/sam_road/save/experiments/"*"/${BASE_RUN_ID}/"last.ckpt "$PROJ_HOME/sam_road/save/experiments/"*"/${BASE_RUN_ID}/"*.ckpt 2>/dev/null | head -1 || true)}"
TAG="${TAG:-model1_${BASE_RUN_ID}}"

if [ -z "$BASE_CKPT" ] || [ ! -f "$BASE_CKPT" ]; then
    echo "ERROR: Base checkpoint not found for BASE_RUN_ID=$BASE_RUN_ID. Pass BASE_CFG and BASE_CKPT explicitly."
    exit 1
fi

SCRATCH="/scratch/$USER/$SLURM_JOB_ID"
WORKDIR="$SCRATCH/sam_road"
mkdir -p "$WORKDIR" "$PROJ_HOME/sam_road/save/experiment_logs" logs

echo "[1/4] Staging SpaceNet to NVMe scratch ($WORKDIR/spacenet)..."
cp -r "$PROJ_HOME/sam_road/spacenet" "$WORKDIR/spacenet"
for item in "$PROJ_HOME/sam_road/"*; do
    base=$(basename "$item")
    [ "$base" = "spacenet" ] && continue
    ln -s "$item" "$WORKDIR/$base"
done

module purge
module load python
source ~/envs/samroad/bin/activate
export PYTHONPATH="$PROJ_HOME/extensions:$WORKDIR:${PYTHONPATH:-}"
cd "$WORKDIR"

REUSE_ARGS=()
[ -d "$PROJ_HOME/sam_road/save/spacenet_val_${BASE_RUN_ID}/graph" ] && REUSE_ARGS+=(--val_reuse_dir "$PROJ_HOME/sam_road/save/spacenet_val_${BASE_RUN_ID}")
[ -d "$PROJ_HOME/sam_road/save/spacenet_test_${BASE_RUN_ID}/graph" ] && REUSE_ARGS+=(--test_reuse_dir "$PROJ_HOME/sam_road/save/spacenet_test_${BASE_RUN_ID}")

echo "[2/4] Training BridgeClosureNet on BASE_RUN_ID=$BASE_RUN_ID (TAG=$TAG)..."
python3 "$PROJ_HOME/scripts/train_bridge_closure.py" \
    --base_config "$BASE_CFG" \
    --base_checkpoint "$BASE_CKPT" \
    --tag "$TAG" \
    --train_patches_per_edge 4 \
    --eval_patches_per_edge 16 \
    "${REUSE_ARGS[@]}" \
    2>&1 | tee "$PROJ_HOME/sam_road/save/experiment_logs/hpc_${TAG}.log"

echo "[3/4] Running DeepGlobe Zero-Shot Eval on base checkpoint ($BASE_RUN_ID) if missing..."
DG_DIR="$PROJ_HOME/sam_road/save/deepglobe_${BASE_RUN_ID}"
if [ ! -f "$DG_DIR/deepglobe_metrics.json" ]; then
    python3 "$PROJ_HOME/scripts/evaluate_deepglobe.py" \
        --config "$BASE_CFG" \
        --checkpoint "$BASE_CKPT" \
        --run_id "$BASE_RUN_ID" \
        --output_dir "$DG_DIR"
else
    echo "DeepGlobe metrics already present at $DG_DIR/deepglobe_metrics.json"
fi

echo "[4/4] Cleaning scratch..."
cd ~
rm -rf "$SCRATCH"
echo "=== Model 1 complete! Results in $PROJ_HOME/sam_road/save/${TAG}_summary.json: $(date) ==="
