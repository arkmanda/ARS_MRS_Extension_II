#!/bin/bash
set -euo pipefail

WORKSPACE="/home/arkajit/ARS_MRS_Fixed"
RESULTS_DIR="$WORKSPACE/results/paper_scale_cpu"
LOG_DIR="$RESULTS_DIR/logs"
LOCK_FILE="$RESULTS_DIR/.post_training.lock"

RUN_ID="$(date -u +"%Y%m%d_%H%M%S")"
ARS_LOG="$LOG_DIR/sim_ars_manual_${RUN_ID}.log"
MRS_LOG="$LOG_DIR/sim_mrs_manual_${RUN_ID}.log"
VIS_LOG="$LOG_DIR/visualization_manual_${RUN_ID}.log"
ADV_LOG="$LOG_DIR/advanced_metrics_manual_${RUN_ID}.log"

mkdir -p "$LOG_DIR"
cd "$WORKSPACE" || exit 1

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
	echo "Another post-training run is already active. Stop it before restarting."
	exit 1
fi

echo "Run ID: $RUN_ID"

ln -sfn "$(basename "$ARS_LOG")" "$LOG_DIR/sim_ars_manual.log"
ln -sfn "$(basename "$MRS_LOG")" "$LOG_DIR/sim_mrs_manual.log"
ln -sfn "$(basename "$VIS_LOG")" "$LOG_DIR/visualization_manual.log"
ln -sfn "$(basename "$ADV_LOG")" "$LOG_DIR/advanced_metrics_manual.log"

echo "Starting ARS Simulation on GPU..."
python -u simulation.py --model ars --config results/paper_scale_cpu/config_ars.json --checkpoint savedagents/ars/checkpoint_day_10.pkl --days 100 --enable-birth-death --device gpu --output-dir results/paper_scale_cpu 2>&1 | tee "$ARS_LOG" &
P1=$!

echo "Starting MRS Simulation on GPU..."
python -u simulation.py --model mrs --config results/paper_scale_cpu/config_mrs.json --checkpoint savedagents/mrs/checkpoint_day_10.pkl --days 100 --enable-birth-death --device gpu --output-dir results/paper_scale_cpu 2>&1 | tee "$MRS_LOG" &
P2=$!

set +e
wait "$P1"
RC1=$?
wait "$P2"
RC2=$?
set -e

if [ "$RC1" -ne 0 ] || [ "$RC2" -ne 0 ]; then
	echo "Simulation failed (ARS rc=$RC1, MRS rc=$RC2)."
	exit 1
fi

echo "Running Visualization..."
python -u visualization.py --ars-results results/paper_scale_cpu/simulation_results_ars.json --mrs-results results/paper_scale_cpu/simulation_results_mrs.json --output-dir results/paper_scale_cpu/plots 2>&1 | tee "$VIS_LOG"

echo "Calculating Advanced Metrics..."
python -u advanced_metrics.py --ars-results results/paper_scale_cpu/simulation_results_ars.json --mrs-results results/paper_scale_cpu/simulation_results_mrs.json --output-dir results/paper_scale_cpu/plots 2>&1 | tee "$ADV_LOG"

echo "All complete!"
