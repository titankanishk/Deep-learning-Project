#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SAM_ROAD_DIR="${PROJECT_DIR}/sam_road"
CONFIG_DIR="${SAM_ROAD_DIR}/experiments/configs"
LOG_DIR="${SAM_ROAD_DIR}/save/experiment_logs"
PROJECT_BUDGET_FILE="${SAM_ROAD_DIR}/experiments/.budget_start_epoch"
PROJECT_BUDGET_SECONDS=$((14 * 24 * 60 * 60))
mkdir -p "${LOG_DIR}"

if ! nvidia-smi >/dev/null 2>&1; then
    echo "GPU unavailable; no experiment was launched." >&2
    exit 2
fi

cd "${SAM_ROAD_DIR}"
if [[ ! -f "${PROJECT_BUDGET_FILE}" ]]; then
    date -u +%s > "${PROJECT_BUDGET_FILE}"
fi
PROJECT_START_EPOCH="$(cat "${PROJECT_BUDGET_FILE}")"
PROJECT_DEADLINE_EPOCH=$((PROJECT_START_EPOCH + PROJECT_BUDGET_SECONDS))
exec 9>"${LOG_DIR}/gpu.lock"
if ! flock -n 9; then
    echo "Another logged experiment owns the single-GPU lock." >&2
    exit 3
fi

run_one() {
    local name="$1"
    local config="$2"
    local seed="$3"
    local schedule="$4"
    local log_file="${LOG_DIR}/${name}_seed${seed}_${schedule}.log"
    local now remaining
    now="$(date -u +%s)"
    remaining=$((PROJECT_DEADLINE_EPOCH - now))
    if (( remaining <= 0 )); then
        echo "14-day project window expired; stopping before ${name}." | tee -a "${log_file}"
        exit 4
    fi
    local args=(--config "${config}" --seed "${seed}")
    if [[ "${schedule}" == "short" ]]; then
        args+=(--short)
    fi

    if python3 -c '
import csv, sys, yaml, os
if not os.path.exists("results.csv"): sys.exit(1)
rows = list(csv.DictReader(open("results.csv")))
for r in rows:
    if r.get("status") == "completed" and r.get("seed") == sys.argv[2] and not ("--fast_dev_run" in r.get("flags", "")):
        cfg_file = r.get("config", "")
        if os.path.exists(cfg_file):
            try:
                eff = yaml.safe_load(open(cfg_file))
                src = str(eff.get("SOURCE_CONFIG", ""))
                is_short = bool(eff.get("SHORT_TIME_LIMIT", False))
                if (src == sys.argv[1] or src.endswith("/" + os.path.basename(sys.argv[1])) or os.path.basename(src) == os.path.basename(sys.argv[1])) and is_short == (sys.argv[3] == "short"):
                    sys.exit(0)
            except Exception:
                pass
sys.exit(1)
' "${config}" "${seed}" "${schedule}"; then
        echo "[$(date -Is)] Skipping ${name}, seed=${seed}, schedule=${schedule} (already completed in results.csv)" | tee -a "${log_file}"
        return 0
    fi

    echo "[$(date -Is)] Starting ${name}, seed=${seed}, schedule=${schedule}; config=${config}" | tee -a "${log_file}"
    local run_status=0
    timeout --signal=TERM --kill-after=600s "${remaining}s" \
        env WANDB_MODE=offline python3 train.py "${args[@]}" 2>&1 | tee -a "${log_file}" || run_status=$?
    if (( run_status == 0 )); then
        echo "[$(date -Is)] Completed ${name}, seed=${seed}, schedule=${schedule}" | tee -a "${log_file}"
    else
        echo "[$(date -Is)] FAILED ${name}, seed=${seed}, schedule=${schedule} (exit code ${run_status})" | tee -a "${log_file}"
    fi
}

evaluate_one() {
    local log_file="$1"
    local run_id now remaining
    run_id="$(sed -n 's/.*Experiment run_id=\([0-9a-f]\{12\}\);.*/\1/p' "${log_file}" | tail -n 1)"
    if [[ -z "${run_id}" ]]; then
        echo "Could not find the logged run ID in ${log_file}" >&2
        exit 6
    fi

    if python3 -c '
import csv, json, sys, os
if not os.path.exists("results.csv"): sys.exit(1)
rows = list(csv.DictReader(open("results.csv")))
for r in rows:
    if r.get("run_id") == sys.argv[1]:
        try:
            m = json.loads(r.get("metrics") or "{}")
            if "spacenet_test" in m and "deepglobe_zero_shot" in m:
                sys.exit(0)
        except Exception:
            pass
sys.exit(1)
' "${run_id}"; then
        echo "[$(date -Is)] Skipping evaluation for ${run_id} (already evaluated in results.csv)"
        return 0
    fi
    now="$(date -u +%s)"
    remaining=$((PROJECT_DEADLINE_EPOCH - now))
    if (( remaining <= 0 )); then
        echo "14-day project window expired before final evaluation." >&2
        exit 7
    fi
    timeout --signal=TERM --kill-after=600s "${remaining}s" \
        python3 "${PROJECT_DIR}/scripts/evaluate_logged_run.py" --run_id "${run_id}" 2>&1 | \
        tee -a "${LOG_DIR}/${run_id}_evaluation.log"
}

run_one spacenet_samroadpp_baseline "${CONFIG_DIR}/spacenet_samroadpp_baseline_short.yaml" 42 short
run_one spacenet_samroadpp_baseline "${CONFIG_DIR}/spacenet_samroadpp_baseline_full.yaml" 42 full
evaluate_one "${LOG_DIR}/spacenet_samroadpp_baseline_seed42_full.log"

# Add Contribution A changes in order so each step is attributable.
for variant in a1_softmax a2_sources a2_false_positives a3_nms_gt; do
    run_one "screen_${variant}" "${CONFIG_DIR}/screen_${variant}.yaml" 42 short
done

for seed in 42 43 44; do
    for variant in a0b0 a1b0 a0b1 a1b1; do
        run_one "screen_${variant}" "${CONFIG_DIR}/screen_${variant}.yaml" "${seed}" short
    done
done

python3 "${PROJECT_DIR}/scripts/promote_screen_configs.py" --top_k 2 --epochs 30
