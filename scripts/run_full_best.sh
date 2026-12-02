#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SAM_ROAD_DIR="${PROJECT_DIR}/sam_road"
CONFIG_DIR="${SAM_ROAD_DIR}/experiments/configs"
LOG_DIR="${SAM_ROAD_DIR}/save/experiment_logs"
BUDGET_FILE="${SAM_ROAD_DIR}/experiments/.budget_start_epoch"
BUDGET_SECONDS=$((14 * 24 * 60 * 60))
mkdir -p "${LOG_DIR}"

if ! nvidia-smi >/dev/null 2>&1; then
    echo "GPU unavailable; no full experiment was launched." >&2
    exit 2
fi
if [[ ! -f "${BUDGET_FILE}" ]]; then
    echo "Run the logged screening workflow first; project budget start is missing." >&2
    exit 3
fi

START_EPOCH="$(cat "${BUDGET_FILE}")"
DEADLINE_EPOCH=$((START_EPOCH + BUDGET_SECONDS))
cd "${SAM_ROAD_DIR}"
exec 9>"${LOG_DIR}/gpu.lock"
if ! flock -n 9; then
    echo "Another logged experiment owns the single-GPU lock." >&2
    exit 4
fi

if [[ ! -f "${CONFIG_DIR}/full_best_1.yaml" ]]; then
    python3 "${PROJECT_DIR}/scripts/promote_screen_configs.py" --top_k 2 --epochs 30
fi

for config in "${CONFIG_DIR}"/full_best_*.yaml; do
    [[ -f "${config}" ]] || continue
    name="$(basename "${config}" .yaml)"
    for seed in 42 43 44; do
        now="$(date -u +%s)"
        remaining=$((DEADLINE_EPOCH - now))
        if (( remaining <= 0 )); then
            echo "14-day project window expired; stopping before ${name}, seed=${seed}." >&2
            exit 5
        fi
        log_file="${LOG_DIR}/${name}_seed${seed}_full.log"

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
                if (src == sys.argv[1] or src.endswith("/" + os.path.basename(sys.argv[1])) or os.path.basename(src) == os.path.basename(sys.argv[1])):
                    sys.exit(0)
            except Exception:
                pass
sys.exit(1)
' "${config}" "${seed}"; then
            echo "[$(date -Is)] Skipping ${name}, seed=${seed}, full schedule (already completed in results.csv)" | tee -a "${log_file}"
            run_id="$(sed -n 's/.*Experiment run_id=\([0-9a-f]\{12\}\);.*/\1/p' "${log_file}" 2>/dev/null | tail -n 1)"
            if [[ -n "${run_id}" ]]; then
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
                    continue
                fi
            fi
        else
            echo "[$(date -Is)] Starting ${name}, seed=${seed}, full schedule; config=${config}" | tee -a "${log_file}"
            run_status=0
            extra_args=()
            latest_ckpt="$(python3 -c '
import csv, yaml, sys, os, glob
target_cfg, seed = sys.argv[1], sys.argv[2]
if not os.path.exists("results.csv"): sys.exit(0)
rows = list(csv.DictReader(open("results.csv")))
candidate_dirs = []
for r in rows:
    if r.get("seed") == seed and r.get("status") in {"running", "interrupted"}:
        cfg_file = r.get("config", "")
        if os.path.exists(cfg_file):
            try:
                eff = yaml.safe_load(open(cfg_file))
                if os.path.basename(str(eff.get("SOURCE_CONFIG", ""))) == os.path.basename(target_cfg):
                    save_dir = eff.get("SAVE_DIR", "")
                    if os.path.isdir(save_dir):
                        candidate_dirs.append(save_dir)
            except Exception:
                pass
ckpts = []
for d in candidate_dirs:
    ckpts.extend(glob.glob(os.path.join(d, "*.ckpt")))
if ckpts:
    ckpts.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    print(ckpts[0])
' "${config}" "${seed}")"
            if [[ -n "${latest_ckpt}" && -f "${latest_ckpt}" ]]; then
                echo "[$(date -Is)] Resuming from checkpoint: ${latest_ckpt}" | tee -a "${log_file}"
                extra_args+=(--resume "${latest_ckpt}")
            fi
            timeout --signal=TERM --kill-after=600s "${remaining}s" \
                env WANDB_MODE=offline python3 train.py --config "${config}" --seed "${seed}" "${extra_args[@]}" \
                2>&1 | tee -a "${log_file}" || run_status=$?
            if (( run_status == 0 )); then
                echo "[$(date -Is)] Completed ${name}, seed=${seed}, full schedule" | tee -a "${log_file}"
            else
                echo "[$(date -Is)] FAILED ${name}, seed=${seed}, full schedule (exit code ${run_status})" | tee -a "${log_file}"
            fi
            run_id="$(sed -n 's/.*Experiment run_id=\([0-9a-f]\{12\}\);.*/\1/p' "${log_file}" | tail -n 1)"
        fi
        now="$(date -u +%s)"
        remaining=$((DEADLINE_EPOCH - now))
        if (( remaining <= 0 )); then
            echo "14-day project window expired before final evaluation." >&2
            exit 6
        fi
        timeout --signal=TERM --kill-after=600s "${remaining}s" \
            python3 "${PROJECT_DIR}/scripts/evaluate_logged_run.py" --run_id "${run_id}" 2>&1 | \
            tee -a "${LOG_DIR}/${run_id}_evaluation.log"
    done
done
