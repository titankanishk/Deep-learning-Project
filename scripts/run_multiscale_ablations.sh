#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SAM_ROAD_DIR="${PROJECT_DIR}/sam_road"
CONFIG_DIR="${SAM_ROAD_DIR}/experiments/configs"
LOG_DIR="${SAM_ROAD_DIR}/save/experiment_logs"
mkdir -p "${LOG_DIR}"

if ! nvidia-smi >/dev/null 2>&1; then
    echo "GPU unavailable; no experiment was launched." >&2
    exit 2
fi

cd "${SAM_ROAD_DIR}"
exec 9>"${LOG_DIR}/gpu.lock"
if ! flock -n 9; then
    echo "Another logged experiment owns the single-GPU lock." >&2
    exit 3
fi

eval_validation() {
    local run_id="$1"
    local cfg="$2"
    local ckpt="$3"
    if python3 -c '
import csv, json, sys, os
rows = list(csv.DictReader(open("results.csv")))
for r in rows:
    if r.get("run_id") == sys.argv[1]:
        m = json.loads(r.get("metrics") or "{}")
        if "spacenet_val" in m:
            sys.exit(0)
sys.exit(1)
' "${run_id}"; then
        echo "[$(date -Is)] Skipping validation eval for ${run_id} (already in results.csv)"
        return 0
    fi
    python3 "${PROJECT_DIR}/scripts/evaluate_spacenet.py" \
        --config "${cfg}" \
        --checkpoint "${ckpt}" \
        --run_id "${run_id}" \
        --split validation 2>&1 | tee -a "${LOG_DIR}/${run_id}_val_eval.log"
}

run_and_validate() {
    local name="$1"
    local config="$2"
    local seed="$3"
    local schedule="${4:-short}"
    local log_file="${LOG_DIR}/${name}_seed${seed}_${schedule}.log"

    local args=(--config "${config}" --seed "${seed}" --precision=16)
    if [[ "${schedule}" == "short" ]]; then
        args+=(--short)
    fi

    if ! python3 -c '
import csv, sys, yaml, os
if not os.path.exists("results.csv"): sys.exit(1)
rows = list(csv.DictReader(open("results.csv")))
for r in rows:
    if r.get("status") == "completed" and r.get("seed") == sys.argv[2] and "--fast_dev_run" not in (r.get("flags") or ""):
        cfg_file = r.get("config", "")
        if os.path.exists(cfg_file):
            eff = yaml.safe_load(open(cfg_file))
            src = str(eff.get("SOURCE_CONFIG", ""))
            is_short = bool(eff.get("SHORT_TIME_LIMIT", False))
            if os.path.basename(src) == os.path.basename(sys.argv[1]) and is_short == (sys.argv[3] == "short"):
                sys.exit(0)
sys.exit(1)
' "${config}" "${seed}" "${schedule}"; then
        local latest_ckpt
        latest_ckpt="$(python3 -c '
import csv, yaml, sys, os, glob
target_cfg, seed, sched = sys.argv[1], sys.argv[2], sys.argv[3]
if not os.path.exists("results.csv"): sys.exit(0)
rows = list(csv.DictReader(open("results.csv")))
candidate_dirs = []
for r in rows:
    if r.get("seed") == seed and r.get("status") in {"running", "interrupted"} and "--fast_dev_run" not in (r.get("flags") or ""):
        cfg_file = r.get("config", "")
        if os.path.exists(cfg_file):
            eff = yaml.safe_load(open(cfg_file))
            src = str(eff.get("SOURCE_CONFIG", ""))
            is_short = bool(eff.get("SHORT_TIME_LIMIT", False))
            if os.path.basename(src) == os.path.basename(target_cfg) and is_short == (sched == "short"):
                save_dir = eff.get("SAVE_DIR", "")
                if os.path.isdir(save_dir):
                    candidate_dirs.append(save_dir)
ckpts = []
for d in candidate_dirs:
    ckpts.extend(glob.glob(os.path.join(d, "*.ckpt")))
if ckpts:
    ckpts.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    print(ckpts[0])
' "${config}" "${seed}" "${schedule}")"
        if [[ -n "${latest_ckpt}" && -f "${latest_ckpt}" ]]; then
            echo "[$(date -Is)] Resuming ${name} from checkpoint: ${latest_ckpt}" | tee -a "${log_file}"
            args+=(--resume "${latest_ckpt}")
        fi
        echo "[$(date -Is)] Starting ${name}, seed=${seed}, schedule=${schedule}; config=${config}" | tee -a "${log_file}"
        env WANDB_MODE=offline python3 train.py "${args[@]}" 2>&1 | tee -a "${log_file}"
    else
        echo "[$(date -Is)] Skipping training ${name}, seed=${seed}, schedule=${schedule} (already completed)" | tee -a "${log_file}"
    fi

    local run_info
    run_info="$(python3 -c '
import csv, sys, yaml, os
rows = list(csv.DictReader(open("results.csv")))
for r in reversed(rows):
    if r.get("status") == "completed" and r.get("seed") == sys.argv[2] and "--fast_dev_run" not in (r.get("flags") or ""):
        cfg_file = r.get("config", "")
        if os.path.exists(cfg_file):
            eff = yaml.safe_load(open(cfg_file))
            src = str(eff.get("SOURCE_CONFIG", ""))
            is_short = bool(eff.get("SHORT_TIME_LIMIT", False))
            if os.path.basename(src) == os.path.basename(sys.argv[1]) and is_short == (sys.argv[3] == "short"):
                print(r["run_id"], cfg_file, r["checkpoint"])
                sys.exit(0)
sys.exit(1)
' "${config}" "${seed}" "${schedule}")"
    read -r run_id eff_cfg ckpt_path <<< "${run_info}"
    eval_validation "${run_id}" "${eff_cfg}" "${ckpt_path}"
}

# 1. Validation anchor for existing completed RoadPlus baseline (0f2622ec656b)
if [[ -f "experiments/0f2622ec656b.yaml" ]]; then
    BASE_CKPT="$(python3 -c '
import csv
rows = list(csv.DictReader(open("results.csv")))
r = next((x for x in rows if x.get("run_id") == "0f2622ec656b"), None)
print(r["checkpoint"] if r else "")
')"
    if [[ -n "${BASE_CKPT}" && -f "${BASE_CKPT}" ]]; then
        eval_validation "0f2622ec656b" "experiments/0f2622ec656b.yaml" "${BASE_CKPT}"
    fi
fi

# 2. Controlled screening sequence (pass "full" as 2nd script arg for 5-epoch runs; default "short" = 2h)
SCHEDULE="${1:-short}"
SEED="${2:-42}"

run_and_validate "screen_ms_pair" "${CONFIG_DIR}/screen_ms_pair.yaml" "${SEED}" "${SCHEDULE}"
run_and_validate "screen_ms_pair_corridor" "${CONFIG_DIR}/screen_ms_pair_corridor.yaml" "${SEED}" "${SCHEDULE}"
run_and_validate "screen_ms_pair_corridor_ctx" "${CONFIG_DIR}/screen_ms_pair_corridor_ctx.yaml" "${SEED}" "${SCHEDULE}"
run_and_validate "screen_ms_vit_mid" "${CONFIG_DIR}/screen_ms_vit_mid.yaml" "${SEED}" "${SCHEDULE}"

# Summarize validation TOPO F1 & APLS across baseline + all multi-scale runs and evaluate the top non-baseline winner on SpaceNet test + DeepGlobe zero-shot
BEST_RUN="$(python3 -c '
import csv, json, os, yaml
rows = list(csv.DictReader(open("results.csv")))
candidates = []
for r in rows:
    if r.get("status") != "completed" or "--fast_dev_run" in (r.get("flags") or ""):
        continue
    m = json.loads(r.get("metrics") or "{}")
    sv = m.get("spacenet_val")
    if not sv:
        continue
    cfg_path = r.get("config", "")
    src = os.path.basename(str(yaml.safe_load(open(cfg_path)).get("SOURCE_CONFIG", ""))) if os.path.exists(cfg_path) else ""
    print(f"VAL_SUMMARY | {r['run_id']} | {src:38s} | TOPO_P={sv['topo_precision']:.4f} | TOPO_R={sv['topo_recall']:.4f} | TOPO_F1={sv['topo_f1']:.4f} | APLS={sv['apls']:.4f}")
    if src.startswith("screen_ms_"):
        candidates.append((sv["topo_f1"], sv["apls"], r["run_id"]))
if candidates:
    candidates.sort(reverse=True)
    print("BEST_MS_RUN_ID=" + candidates[0][2])
' | tee "${LOG_DIR}/multiscale_val_summary.txt" | sed -n 's/^BEST_MS_RUN_ID=//p' | tail -n 1)"

if [[ -n "${BEST_RUN}" ]]; then
    echo "[$(date -Is)] Evaluating top validation multi-scale model (${BEST_RUN}) on SpaceNet test and DeepGlobe zero-shot..."
    python3 "${PROJECT_DIR}/scripts/evaluate_logged_run.py" --run_id "${BEST_RUN}" 2>&1 | tee -a "${LOG_DIR}/${BEST_RUN}_final_eval.log"
fi
