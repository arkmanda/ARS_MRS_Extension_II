#!/bin/bash
# run_smoke_test.sh
# Quick validation test: Train ARS + MRS on 3 days, 10 episodes each
# Expected runtime: ~10-15 minutes on GPU
# Output: Checkpoints, metrics, and comparison plots

set -e

WORKSPACE="/home/arkajit/ARS_MRS_Fixed"
cd "$WORKSPACE"

echo "=========================================="
echo "ARS vs MRS Smoke Test"
echo "=========================================="
echo "Date: $(date)"
echo "Workspace: $WORKSPACE"
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Create output directory
mkdir -p results/smoke_test

# -------- TRAIN ARS --------
echo -e "${YELLOW}[1/5] Training ARS baseline (smoke preset)...${NC}"
python train.py \
  --model ars \
  --preset smoke \
  --dataset 100_agents \
  --hardware-profile gtx1650 \
  --seed 42 \
  --results-dir results/smoke_test

echo -e "${GREEN}✓ ARS training complete${NC}"
echo ""

# -------- TRAIN MRS --------
echo -e "${YELLOW}[2/5] Training MRS model (α_r=0.5, ρ=1.5)...${NC}"
python train.py \
  --model mrs \
  --preset smoke \
  --dataset 100_agents \
  --alpha-r 0.5 \
  --rho 1.5 \
  --hardware-profile gtx1650 \
  --seed 42 \
  --results-dir results/smoke_test

echo -e "${GREEN}✓ MRS training complete${NC}"
echo ""

# -------- SIMULATE ARS --------
echo -e "${YELLOW}[3/5] Running ARS simulation (evaluation)...${NC}"
python simulation.py \
  --model ars \
  --config results/smoke_test/config_ars.json \
  --checkpoint "savedagents/ars/checkpoint_day_3.pkl" \
  --episodes 10 \
     --output-dir results/smoke_test

echo -e "${GREEN}✓ ARS simulation complete${NC}"
echo ""

# -------- SIMULATE MRS --------
echo -e "${YELLOW}[4/5] Running MRS simulation (evaluation)...${NC}"
python simulation.py \
  --model mrs \
  --config results/smoke_test/config_mrs.json \
  --checkpoint "savedagents/mrs/checkpoint_day_3.pkl" \
  --episodes 10 \
     --output-dir results/smoke_test

echo -e "${GREEN}✓ MRS simulation complete${NC}"
echo ""

# -------- GENERATE PLOTS --------
echo -e "${YELLOW}[5/5] Generating comparison plots...${NC}"
mkdir -p results/smoke_test/plots/

python visualization.py \
  --ars-results results/smoke_test/simulation_results_ars.json \
  --mrs-results results/smoke_test/simulation_results_mrs.json \
  --output-dir results/smoke_test/plots

echo -e "${GREEN}✓ Comparison plots created${NC}"
echo ""

# -------- SUMMARY --------
echo "=========================================="
echo -e "${GREEN}SMOKE TEST COMPLETE!${NC}"
echo "=========================================="
echo ""
echo "Output location: $WORKSPACE/results/smoke_test/"
echo ""
echo "Generated files:"
echo "  Training:"
echo "    - config_ars.json"
echo "    - config_mrs.json"
echo "    - training_metrics_ars.json"
echo "    - training_metrics_mrs.json"
echo "  Simulation:"
echo "    - simulation_results_ars.json"
echo "    - simulation_results_mrs.json"
echo "  Plots:"
echo "    - plots/daily_distance_comparison.png"
echo "    - plots/social_cohesion_rich_panel.png"
echo "    - plots/metric_bar_comparison.png"
echo ""
echo "Checkpoints saved:"
echo "    - savedagents/ars/checkpoint_day_3.pkl"
echo "    - savedagents/mrs/checkpoint_day_3.pkl"
echo ""
echo "Next steps:"
echo "  1. Review plots in results/smoke_test/plots/"
echo "  2. Check metrics in JSON files"
echo "  3. Run full experiment: bash run_full_experiment.sh"
echo ""
