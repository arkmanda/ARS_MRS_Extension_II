#!/bin/bash
# run_full_experiment.sh
# Full paper-scale experiment: Train ARS + MRS on 10 days, 100 episodes/day
# Expected runtime: 24-48 hours on GPU (depends on hardware)
# Output: Complete training traces, metrics, and publication figures

set -e

WORKSPACE="/home/arkajit/ARS_MRS_Fixed"
cd "$WORKSPACE"

echo "=========================================="
echo "ARS vs MRS Full Paper-Scale Experiment"
echo "=========================================="
echo "Date: $(date)"
echo "Workspace: $WORKSPACE"
echo "Expected runtime: 24-48 hours (GPU dependent)"
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
DATASET="${1:-100_agents}"
SEED="${2:-42}"

echo -e "${BLUE}Configuration:${NC}"
echo "  Dataset: $DATASET"
echo "  Seed: $SEED"
echo "  Presets: paper-scale (10 days train, 100 episodes/day)"
echo ""

# Create output directory
mkdir -p results/paper_scale
mkdir -p results/paper_scale/logs

# -------- TRAIN ARS --------
echo -e "${YELLOW}[1/5] Training ARS baseline...${NC}"
echo "  Duration: ~12-24 hours"
echo "  Checkpoint every 10 days"
echo ""

python train.py \
  --model ars \
  --preset paper-scale \
  --days 10 \
  --episodes 100 \
  --dataset "$DATASET" \
  --device gpu \
  --hardware-profile gtx1650 \
  --seed "$SEED" \
  --results-dir results/paper_scale \
  2>&1 | tee results/paper_scale/logs/train_ars.log

echo -e "${GREEN}✓ ARS training complete${NC}"
TRAIN_ARS_TIME=$(date)
echo ""

# -------- TRAIN MRS --------
echo -e "${YELLOW}[2/5] Training MRS model...${NC}"
echo "  Coefficients: α_r=0.5, ρ=1.5"
echo "  Duration: ~12-24 hours"
echo "  Checkpoint every 10 days"
echo ""

python train.py \
  --model mrs \
  --preset paper-scale \
  --days 10 \
  --episodes 100 \
  --dataset "$DATASET" \
  --alpha-r 0.5 \
  --rho 1.5 \
  --device gpu \
  --hardware-profile gtx1650 \
  --seed "$SEED" \
  --results-dir results/paper_scale \
  2>&1 | tee results/paper_scale/logs/train_mrs.log

echo -e "${GREEN}✓ MRS training complete${NC}"
TRAIN_MRS_TIME=$(date)
echo ""

# -------- SIMULATE ARS --------
echo -e "${YELLOW}[3/5] Running ARS simulation (full eval)...${NC}"
echo "  Using final checkpoint: checkpoint_day_10.pkl"
echo ""

python simulation.py \
  --model ars \
  --config results/paper_scale/config_ars.json \
  --checkpoint "savedagents/ars/checkpoint_day_10.pkl" \
  --days 100 \
  --device cpu \
     --output-dir results/paper_scale \
  2>&1 | tee results/paper_scale/logs/sim_ars.log

echo -e "${GREEN}✓ ARS simulation complete${NC}"
echo ""

# -------- SIMULATE MRS --------
echo -e "${YELLOW}[4/5] Running MRS simulation (full eval)...${NC}"
echo "  Using final checkpoint: checkpoint_day_10.pkl"
echo ""

python simulation.py \
  --model mrs \
  --config results/paper_scale/config_mrs.json \
  --checkpoint "savedagents/mrs/checkpoint_day_10.pkl" \
  --days 100 \
  --device cpu \
     --output-dir results/paper_scale \
  2>&1 | tee results/paper_scale/logs/sim_mrs.log

echo -e "${GREEN}✓ MRS simulation complete${NC}"
echo ""

# -------- GENERATE PUBLICATION PLOTS --------
echo -e "${YELLOW}[5/5] Generating publication figures (300 DPI)...${NC}"
mkdir -p results/paper_scale/plots/

python visualization.py \
  --ars-results results/paper_scale/simulation_results_ars.json \
  --mrs-results results/paper_scale/simulation_results_mrs.json \
  --output-dir results/paper_scale/plots \
  2>&1 | tee results/paper_scale/logs/visualization.log

echo -e "${GREEN}✓ Publication figures created${NC}"
echo ""

# -------- SUMMARY --------
echo "=========================================="
echo -e "${GREEN}FULL EXPERIMENT COMPLETE!${NC}"
echo "=========================================="
echo ""
echo "Output location: $WORKSPACE/results/paper_scale/"
echo ""
echo "Generated files:"
echo ""
echo "  Training Logs:"
echo "    - logs/train_ars.log"
echo "    - logs/train_mrs.log"
echo ""
echo "  Configuration:"
echo "    - config_ars.json"
echo "    - config_mrs.json"
echo ""
echo "  Training Metrics:"
echo "    - training_metrics_ars.json (10 days × 100 episodes)"
echo "    - training_metrics_mrs.json (10 days × 100 episodes)"
echo ""
echo "  Simulation Results:"
echo "    - simulation_results_ars.json (100 simulation days)"
echo "    - simulation_results_mrs.json (100 simulation days)"
echo ""
echo "  Checkpoints (intermediate):"
echo "    - savedagents/ars/checkpoint_day_*.pkl (includes day 10 final checkpoint)"
echo "    - savedagents/mrs/checkpoint_day_*.pkl (includes day 10 final checkpoint)"
echo ""
echo "  Publication Figures (300 DPI):"
echo "    - plots/daily_distance_comparison.png"
echo "    - plots/social_cohesion_rich_panel.png"
echo "    - plots/metric_bar_comparison.png"
echo "    - plots/traffic_reduction_comparison.png"
echo "    - plots/interactive_social_cohesion_dashboard.html"
echo ""
echo "Experiment Duration:"
echo "  ARS training started: (see logs/train_ars.log)"
echo "  MRS training started: (see logs/train_mrs.log)"
echo "  Total computation time: ~$(date +%s) (see logs for details)"
echo ""
echo "Key Metrics Summary:"
echo "  Run: python3 << 'EOF'"
echo "import json"
echo "with open('results/paper_scale/simulation_results_ars.json') as f:"
echo "  ars = json.load(f)"
echo "with open('results/paper_scale/simulation_results_mrs.json') as f:"
echo "  mrs = json.load(f)"
echo "print(f\"ARS Avg Reward: {sum(r for r in ars['episode_metrics']['rewards'])/len(ars['episode_metrics']['rewards']):.4f}\")"
echo "print(f\"MRS Avg Reward: {sum(r for r in mrs['episode_metrics']['rewards'])/len(mrs['episode_metrics']['rewards']):.4f}\")"
echo "print(f\"ARS Reciprocity: {ars['social_cohesion']['reciprocity']['reciprocity']:.4f}\")"
echo "print(f\"MRS Reciprocity: {mrs['social_cohesion']['reciprocity']['reciprocity']:.4f}\")"
echo "EOF"
echo ""
echo "Next steps:"
echo "  1. Review publication figures in results/paper_scale/plots/"
echo "  2. Extract metrics for paper tables"
echo "  3. Run sensitivity analysis: bash run_mrs_sensitivity.sh"
echo ""
