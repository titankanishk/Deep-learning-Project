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

PROJ_HOME="${PROJ_HOME:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_HOME="${DATA_HOME:-$HOME/sam_road_project}"

if [ ! -e "$PROJ_HOME/sam_road/spacenet" ] && [ -e "$DATA_HOME/sam_road/spacenet" ]; then
    ln -sfn "$DATA_HOME/sam_road/spacenet" "$PROJ_HOME/sam_road/spacenet"
fi
if [ ! -e "$PROJ_HOME/sam_road/sam_ckpts" ] && [ -e "$DATA_HOME/sam_road/sam_ckpts" ]; then
    ln -sfn "$DATA_HOME/sam_road/sam_ckpts" "$PROJ_HOME/sam_road/sam_ckpts"
fi

BASE_RUN_ID="${BASE_RUN_ID:-}"
BASE_CFG="${BASE_CFG:-}"
BASE_CKPT="${BASE_CKPT:-}"

find_cfg() {
    local rid="$1"
    for c_cand in "$PROJ_HOME/sam_road/experiments/${rid}.yaml" "$DATA_HOME/sam_road/experiments/${rid}.yaml"; do
        if [ -f "$c_cand" ]; then
            echo "$c_cand"
            return 0
        fi
    done
    return 1
}

find_ckpt_for_run() {
    local rid="$1"
    ls -t "$PROJ_HOME/sam_road/save/experiments/"*"/${rid}/"latest-epoch=*.ckpt \
          "$PROJ_HOME/sam_road/save/experiments/"*"/${rid}/"last.ckpt \
          "$PROJ_HOME/sam_road/save/experiments/"*"/${rid}/"*.ckpt \
          "$DATA_HOME/sam_road/save/experiments/"*"/${rid}/"latest-epoch=*.ckpt \
          "$DATA_HOME/sam_road/save/experiments/"*"/${rid}/"last.ckpt \
          "$DATA_HOME/sam_road/save/experiments/"*"/${rid}/"*.ckpt 2>/dev/null | head -1 || true
}

if [ -n "$BASE_RUN_ID" ]; then
    [ -z "$BASE_CFG" ] && BASE_CFG=$(find_cfg "$BASE_RUN_ID" || true)
    [ -z "$BASE_CKPT" ] && BASE_CKPT=$(find_ckpt_for_run "$BASE_RUN_ID")
else
    # Auto-select newest available base checkpoint (prefer completed Model 2, then 93aafa0ec98e, then screen_ms_vit_mid).
    for cand_ckpt in $(ls -t \
        "$PROJ_HOME/sam_road/save/experiments/model2_decoupled_head/"*"/"latest-epoch=*.ckpt \
        "$PROJ_HOME/sam_road/save/experiments/model2_decoupled_head/"*"/"last.ckpt \
        "$PROJ_HOME/sam_road/save/experiments/model2_decoupled_head/"*"/"*.ckpt \
        "$DATA_HOME/sam_road/save/experiments/model2_decoupled_head/"*"/"latest-epoch=*.ckpt \
        "$DATA_HOME/sam_road/save/experiments/model2_decoupled_head/"*"/"*.ckpt \
        "$PROJ_HOME/sam_road/save/experiments/"*"/93aafa0ec98e/"*.ckpt \
        "$DATA_HOME/sam_road/save/experiments/"*"/93aafa0ec98e/"*.ckpt \
        "$PROJ_HOME/sam_road/save/experiments/screen_ms_vit_mid/"*"/"*.ckpt \
        "$DATA_HOME/sam_road/save/experiments/screen_ms_vit_mid/"*"/"*.ckpt 2>/dev/null || true); do
        cand_rid=$(basename "$(dirname "$cand_ckpt")")
        cand_cfg=$(find_cfg "$cand_rid" || true)
        if [ -f "$cand_ckpt" ] && [ -n "$cand_cfg" ]; then
            BASE_CKPT=$(readlink -f "$cand_ckpt")
            BASE_CFG="$cand_cfg"
            BASE_RUN_ID="$cand_rid"
            break
        fi
    done
fi
TAG="${TAG:-model1_${BASE_RUN_ID}}"

echo "PROJ_HOME=$PROJ_HOME | DATA_HOME=$DATA_HOME | BASE_RUN_ID=$BASE_RUN_ID"
echo "BASE_CFG=$BASE_CFG | BASE_CKPT=$BASE_CKPT"
if [ -z "$BASE_CFG" ] || [ ! -f "$BASE_CFG" ] || [ -z "$BASE_CKPT" ] || [ ! -f "$BASE_CKPT" ]; then
    echo "ERROR: Base config/checkpoint not found for BASE_RUN_ID=$BASE_RUN_ID."
    exit 1
fi

SCRATCH="/scratch/$USER/$SLURM_JOB_ID"
WORKDIR="$SCRATCH/sam_road"
mkdir -p "$WORKDIR" "$PROJ_HOME/sam_road/save/experiment_logs" "$PROJ_HOME/logs"

echo "[1/4] Staging SpaceNet to NVMe scratch ($WORKDIR/spacenet)..."
cp -rL "$PROJ_HOME/sam_road/spacenet" "$WORKDIR/spacenet"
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
for root in "$PROJ_HOME" "$DATA_HOME"; do
    if [ -z "${VAL_REUSE_FOUND:-}" ] && [ -d "$root/sam_road/save/spacenet_val_${BASE_RUN_ID}/graph" ]; then
        REUSE_ARGS+=(--val_reuse_dir "$root/sam_road/save/spacenet_val_${BASE_RUN_ID}")
        VAL_REUSE_FOUND=1
    fi
    if [ -z "${TEST_REUSE_FOUND:-}" ] && [ -d "$root/sam_road/save/spacenet_test_${BASE_RUN_ID}/graph" ]; then
        REUSE_ARGS+=(--test_reuse_dir "$root/sam_road/save/spacenet_test_${BASE_RUN_ID}")
        TEST_REUSE_FOUND=1
    fi
done

echo "[2/4] Training BridgeClosureNet on BASE_RUN_ID=$BASE_RUN_ID (TAG=$TAG)..."
python3 "$PROJ_HOME/scripts/train_bridge_closure.py" \
    --base_config "$BASE_CFG" \
    --base_checkpoint "$BASE_CKPT" \
    --tag "$TAG" \
    --train_patches_per_edge 4 \
    --eval_patches_per_edge 16 \
    "${REUSE_ARGS[@]}" \
    2>&1 | tee "$PROJ_HOME/sam_road/save/experiment_logs/hpc_${TAG}.log"

echo "[3/4] Running DeepGlobe Zero-Shot Eval on base checkpoint ($BASE_RUN_ID) if available..."
DG_OUT="$PROJ_HOME/sam_road/save/deepglobe_${BASE_RUN_ID}"
DG_DATA=""
for cand in "$PROJ_HOME/data/deepglobe_roads/datasetdg/ROAD/eval" "$DATA_HOME/data/deepglobe_roads/datasetdg/ROAD/eval"; do
    if [ -d "$cand/images" ]; then
        DG_DATA="$cand"
        break
    fi
done
if [ -n "$DG_DATA" ] && [ ! -f "$DG_OUT/deepglobe_metrics.json" ]; then
    python3 "$PROJ_HOME/scripts/evaluate_deepglobe.py" \
        --config "$BASE_CFG" \
        --checkpoint "$BASE_CKPT" \
        --run_id "$BASE_RUN_ID" \
        --data_dir "$DG_DATA" \
        --output_dir "$DG_OUT"
else
    echo "Skipping DeepGlobe step (either metrics exist or eval images not found)."
fi

echo "[4/4] Cleaning scratch..."
cd ~
rm -rf "$SCRATCH"
echo "=== Model 1 complete! Results in $PROJ_HOME/sam_road/save/${TAG}_summary.json: $(date) ==="
