#!/bin/bash
# run_single_experiment.sh
# Template for running a custom single experiment
# Usage: bash run_single_experiment.sh [model] [alpha-r] [rho] [days] [episodes]
#
# Examples:
#   bash run_single_experiment.sh ars
#   bash run_single_experiment.sh mrs 0.5 1.5 30 100
#

set -e

WORKSPACE="/home/arkajit/ARS_MRS_Fixed"
cd "$WORKSPACE"

# Parse arguments
MODEL="${1:-ars}"
ALPHA_R="${2:-0.5}"
RHO="${3:-1.5}"
NUM_DAYS="${4:-3}"
EPISODES_PER_DAY="${5:-10}"
SEED="${6:-42}"

# Determine preset duration
if [ "$NUM_DAYS" -le 3 ]; then
  PRESET="smoke"
  DESC="smoke test"
elif [ "$NUM_DAYS" -le 10 ]; then
  PRESET="paper-scale"
  DESC="medium run"
else
  PRESET="paper-scale"
  DESC="full run"
fi

echo "=========================================="
echo "Single Experiment: $MODEL"
echo "=========================================="
echo "Configuration:"
echo "  Model: $MODEL"
if [ "$MODEL" = "mrs" ]; then
  echo "  α_r: $ALPHA_R (revenue weight)"
  echo "  ρ: $RHO (risk aversion)"
fi
echo "  Duration: $NUM_DAYS days, $EPISODES_PER_DAY episodes/day ($DESC)"
echo "  Seed: $SEED"
echo "  Workspace: $WORKSPACE"
echo ""

# Create output directory
mkdir -p results/single_run
RUN_ID="${MODEL}_a${ALPHA_R}_r${RHO}_d${NUM_DAYS}"
mkdir -p "results/single_run/$RUN_ID"

# -------- TRAIN --------
echo "Step 1: Training ($MODEL preset=$PRESET)..."
echo ""

TRAIN_ARGS=(
  "--model" "$MODEL"
  "--preset" "$PRESET"
  "--days" "$NUM_DAYS"
  "--episodes" "$EPISODES_PER_DAY"
  "--dataset" "100_agents"
  "--hardware-profile" "gtx1650"
  "--seed" "$SEED"
  "--results-dir" "results/single_run/$RUN_ID"
)

if [ "$MODEL" = "mrs" ]; then
  TRAIN_ARGS+=(
    "--alpha-r" "$ALPHA_R"
    "--rho" "$RHO"
  )
fi

python train.py "${TRAIN_ARGS[@]}"

echo ""
echo "Step 2: Finding checkpoint..."

# Use actual requested day as final checkpoint day.
CPT_DAY="$NUM_DAYS"
CHECKPOINT="savedagents/${MODEL}/checkpoint_day_${CPT_DAY}.pkl"

if [ ! -f "$CHECKPOINT" ]; then
  echo "Requested checkpoint not found for day ${CPT_DAY}; searching latest checkpoint..."
  CHECKPOINT=$(ls -1 "savedagents/${MODEL}"/checkpoint_day_*.pkl 2>/dev/null | sort -V | tail -n 1 || true)
fi

if [ -z "$CHECKPOINT" ] || [ ! -f "$CHECKPOINT" ]; then
  echo "No checkpoint found under savedagents/${MODEL}/"
  exit 1
fi

echo "Using checkpoint: $CHECKPOINT"
echo ""

# -------- SIMULATE --------
echo "Step 3: Running simulation (evaluation phase)..."
echo ""

SIM_ARGS=(
  "--model" "$MODEL"
  "--config" "results/single_run/$RUN_ID/config_${MODEL}.json"
  "--checkpoint" "$CHECKPOINT"
  "--episodes" "20"
  "--output-dir" "results/single_run/$RUN_ID"
)

python simulation.py "${SIM_ARGS[@]}"

echo ""
echo "=========================================="
echo "SINGLE EXPERIMENT COMPLETE!"
echo "=========================================="
echo ""
echo "Results in: results/single_run/$RUN_ID/"
echo ""
echo "Files generated:"
echo "  - config_${MODEL}.json (experiment config)"
echo "  - training_metrics_${MODEL}.json (training trace)"
echo "  - simulation_results_${MODEL}.json (evaluation metrics)"
echo ""
echo "To view results:"
echo "  python3 -m json.tool results/single_run/$RUN_ID/simulation_results_${MODEL}.json | head -100"
echo ""
