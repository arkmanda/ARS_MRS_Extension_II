#!/bin/bash
set -u

WORKSPACE="/home/arkajit/ARS_MRS_Fixed"
RESULTS_DIR="$WORKSPACE/results/paper_scale_cpu"
LOG_DIR="$RESULTS_DIR/logs"
STATUS_FILE="$RESULTS_DIR/RUN_STATUS.txt"
DONE_FLAG="$RESULTS_DIR/DONE.flag"
ALERT_FLAG="$RESULTS_DIR/ALERT.flag"

mkdir -p "$LOG_DIR"
cd "$WORKSPACE" || exit 1

append_status() {
  echo "$1 $(date -u)" | tee -a "$STATUS_FILE"
}

raise_alert() {
  local msg="$1"
  printf "ALERT %s\n%s\n" "$(date -u)" "$msg" > "$ALERT_FLAG"
  append_status "ALERT $msg"
}

run_cmd() {
  local stage="$1"
  local logfile="$2"
  shift 2

  append_status "STAGE_START $stage"
  "$@" 2>&1 | tee "$logfile"
  local rc=${PIPESTATUS[0]}

  if [ "$rc" -eq 0 ]; then
    append_status "STAGE_DONE $stage"
    return 0
  fi

  append_status "STAGE_FAIL $stage rc=$rc"
  return "$rc"
}

rm -f "$DONE_FLAG" "$ALERT_FLAG"
: > "$STATUS_FILE"
append_status "START"

# Preflight syntax check (catches syntax errors before long run)
if ! python -m py_compile train.py simulation.py visualization.py advanced_metrics.py config.py >/tmp/ars_mrs_pycompile.log 2>&1; then
  cat /tmp/ars_mrs_pycompile.log >> "$LOG_DIR/preflight_syntax.log"
  raise_alert "Preflight syntax check failed. See logs/preflight_syntax.log"
  exit 1
fi
append_status "PREFLIGHT_OK"

ARS_CPU_CMD=(python -u train.py --model ars --preset paper-scale --days 10 --episodes 100 --dataset 100_agents --enable-birth-death --initial-active-agents 40 --device cpu --hardware-profile cpu_safe --seed 42 --results-dir results/paper_scale_cpu --resume-latest --checkpoint-interval 1)
MRS_CPU_CMD=(python -u train.py --model mrs --preset paper-scale --days 10 --episodes 100 --dataset 100_agents --enable-birth-death --initial-active-agents 40 --alpha-r 0.5 --rho 1.5 --device cpu --hardware-profile cpu_safe --seed 42 --results-dir results/paper_scale_cpu --resume-latest --checkpoint-interval 1)

if ! run_cmd "TRAIN_ARS_CPU" "$LOG_DIR/train_ars.log" "${ARS_CPU_CMD[@]}"; then
  raise_alert "ARS training failed on CPU."
  exit 1
fi

if ! run_cmd "TRAIN_MRS_CPU" "$LOG_DIR/train_mrs.log" "${MRS_CPU_CMD[@]}"; then
  raise_alert "MRS training failed on CPU."
  exit 1
fi

if ! run_cmd "SIM_ARS_GPU" "$LOG_DIR/sim_ars.log" python -u simulation.py --model ars --config results/paper_scale_cpu/config_ars.json --checkpoint savedagents/ars/checkpoint_day_10.pkl --days 100 --enable-birth-death --device gpu --output-dir results/paper_scale_cpu; then
  raise_alert "ARS simulation failed."
  exit 1
fi

if ! run_cmd "SIM_MRS_GPU" "$LOG_DIR/sim_mrs.log" python -u simulation.py --model mrs --config results/paper_scale_cpu/config_mrs.json --checkpoint savedagents/mrs/checkpoint_day_10.pkl --days 100 --enable-birth-death --device gpu --output-dir results/paper_scale_cpu; then
  raise_alert "MRS simulation failed."
  exit 1
fi

if ! run_cmd "VISUALIZATION" "$LOG_DIR/visualization.log" python -u visualization.py --ars-results results/paper_scale_cpu/simulation_results_ars.json --mrs-results results/paper_scale_cpu/simulation_results_mrs.json --output-dir results/paper_scale_cpu/plots; then
  raise_alert "Visualization failed."
  exit 1
fi

if ! run_cmd "ADVANCED_METRICS" "$LOG_DIR/advanced_metrics.log" python -u advanced_metrics.py --ars-results results/paper_scale_cpu/simulation_results_ars.json --mrs-results results/paper_scale_cpu/simulation_results_mrs.json --output-dir results/paper_scale_cpu/plots; then
  raise_alert "Advanced Metrics generation failed."
  exit 1
fi

append_status "DONE"
touch "$DONE_FLAG"
exit 0
