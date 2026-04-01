#!/bin/bash
# run_mrs_sensitivity.sh
# MRS coefficient sensitivity analysis
# Grid search over α_r and ρ to understand parameter impact
# Generated output: Sensitivity matrices for all 14 metrics

set -e

WORKSPACE="/home/arkajit/ARS_MRS_Fixed"
cd "$WORKSPACE"

echo "=========================================="
echo "MRS Sensitivity Analysis"
echo "=========================================="
echo "Date: $(date)"
echo "Workspace: $WORKSPACE"
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Grid parameters
ALPHA_R_VALUES=(0.3 0.5 0.7)           # Revenue weight
RHO_VALUES=(0.5 1.0 1.5 2.0)           # Risk aversion (CRRA exponent)
DATASET="${1:-100_agents}"
PRESET="${2:-smoke}"                    # Use smoke for faster feedback
SEED="${3:-42}"

TOTAL_RUNS=$((${#ALPHA_R_VALUES[@]} * ${#RHO_VALUES[@]}))
RUN_NUM=0

echo -e "${BLUE}Configuration:${NC}"
echo "  Dataset: $DATASET"
echo "  Preset: $PRESET"
echo "  α_r values: ${ALPHA_R_VALUES[*]}"
echo "  ρ values: ${RHO_VALUES[*]}"
echo "  Total grid points: $TOTAL_RUNS"
echo "  Seeds: $SEED"
echo ""

# Create output directory
mkdir -p results/sensitivity_analysis
mkdir -p results/sensitivity_analysis/logs
mkdir -p results/sensitivity_analysis/configs
mkdir -p results/sensitivity_analysis/results

# -------- GRID SEARCH --------
echo -e "${YELLOW}Running grid search...${NC}"
echo ""

# Store results for aggregation
declare -A results_map

for alpha_r in "${ALPHA_R_VALUES[@]}"; do
  for rho in "${RHO_VALUES[@]}"; do
    RUN_NUM=$((RUN_NUM + 1))
    RUN_ID="mr_${alpha_r}_rho_${rho}"
    
    echo -e "${BLUE}[$RUN_NUM/$TOTAL_RUNS] α_r=$alpha_r, ρ=$rho${NC}"
    echo "  Run ID: $RUN_ID"
    echo "  Training..."
    
    # Train
    python train.py \
      --model mrs \
      --preset "$PRESET" \
      --dataset "$DATASET" \
      --alpha-r "$alpha_r" \
      --rho "$rho" \
      --hardware-profile gtx1650 \
      --seed "$SEED" \
      --results-dir "results/sensitivity_analysis/configs/$RUN_ID" \
      2>&1 | tee "results/sensitivity_analysis/logs/${RUN_ID}_train.log"
    
    # Use the configured number of training days for checkpoint selection.
    CPT_DAY=$(python3 - <<EOFPY
import json
cfg_path = "results/sensitivity_analysis/configs/$RUN_ID/config_mrs.json"
with open(cfg_path) as f:
    cfg = json.load(f)
print(int(cfg.get("num_days", 0)))
EOFPY
)

    if [ -z "$CPT_DAY" ] || [ "$CPT_DAY" -le 0 ]; then
      echo "  Could not determine checkpoint day from config for $RUN_ID"
      exit 1
    fi
    
    echo "  Simulating..."
    
    # Simulate
    python simulation.py \
      --model mrs \
      --config "results/sensitivity_analysis/configs/$RUN_ID/config_mrs.json" \
      --checkpoint "savedagents/mrs/checkpoint_day_${CPT_DAY}.pkl" \
      --episodes 10 \
       --output-dir "results/sensitivity_analysis/results/$RUN_ID" \
      2>&1 | tee "results/sensitivity_analysis/logs/${RUN_ID}_sim.log"
    
    echo -e "${GREEN}  ✓ Complete${NC}"
    echo ""
  done
done

# -------- AGGREGATE RESULTS --------
echo -e "${YELLOW}Aggregating results...${NC}"

python3 << 'EOFPYTHON'
import json
import os
from collections import defaultdict

sensitivity_dir = "results/sensitivity_analysis/results"
output_file = "results/sensitivity_analysis/sensitivity_matrix.json"

# Storage for aggregated metrics
sensitivity_data = defaultdict(lambda: defaultdict(dict))

# Iterate over all runs
for run_dir in os.listdir(sensitivity_dir):
    if not os.path.isdir(os.path.join(sensitivity_dir, run_dir)):
        continue
    
    # Parse run parameters
    parts = run_dir.split("_")
    if len(parts) >= 4:
        alpha_r = float(parts[1])
        rho = float(parts[3])
        
        # Load results
        results_file = os.path.join(sensitivity_dir, run_dir, "simulation_results_mrs.json")
        if os.path.exists(results_file):
            with open(results_file) as f:
                results = json.load(f)
            
            # Extract key metrics
            em = results.get("episode_metrics", {})

            def avg_or_zero(key):
              arr = em.get(key, [])
              return (sum(arr) / len(arr)) if arr else 0.0

            metrics = {
              "avg_reward": avg_or_zero("rewards"),
              "avg_distance": avg_or_zero("total_distance_sharing"),
              "avg_acceptance_rate": avg_or_zero("rider_acceptance_rate_percent"),
              "avg_utilization": avg_or_zero("avg_vehicle_utilization"),
              "avg_traffic_reduction": avg_or_zero("traffic_reduction_percent"),
            }
            
            # Add social cohesion
            if "social_cohesion" in results:
                cohesion = results["social_cohesion"]
                if "reciprocity" in cohesion:
                    metrics["reciprocity"] = cohesion["reciprocity"].get("reciprocity", 0)
                if "clustering" in cohesion:
                    metrics["clustering"] = cohesion["clustering"].get("avg_clustering_coefficient", 0)
                if "assortativity" in cohesion:
                    metrics["assortativity"] = cohesion["assortativity"].get("assortativity_coefficient", 0)
            
            sensitivity_data[alpha_r][rho] = metrics

# Save aggregated data
with open(output_file, "w") as f:
    json.dump(dict(sensitivity_data), f, indent=2)

print(f"✓ Sensitivity matrix saved to {output_file}")
print("")
print("Sensitivity Matrix Summary:")
print("═" * 70)
print(f"{'α_r':>6} {'ρ':>6} {'Reward':>10} {'Reciprocity':>12} {'TrafficRed%':>12}")
print("─" * 70)

for alpha_r in sorted([float(k) for k in sensitivity_data.keys()]):
    for rho in sorted([float(k) for k in sensitivity_data[alpha_r].keys()]):
        m = sensitivity_data[alpha_r][rho]
        print(f"{alpha_r:>6.1f} {rho:>6.1f} {m.get('avg_reward', 0):>10.4f} {m.get('reciprocity', 0):>12.4f} {m.get('avg_traffic_reduction', 0):>12.4f}")

print("═" * 70)
EOFPYTHON

echo -e "${GREEN}✓ Results aggregated${NC}"
echo ""

# -------- SUMMARY --------
echo "=========================================="
echo -e "${GREEN}SENSITIVITY ANALYSIS COMPLETE!${NC}"
echo "=========================================="
echo ""
echo "Output location: $WORKSPACE/results/sensitivity_analysis/"
echo ""
echo "Generated files:"
echo "  - sensitivity_matrix.json (aggregated metrics over grid)"
echo "  - configs/ (per-run configurations)"
echo "  - results/ (per-run simulation results)"
echo "  - logs/ (per-run training and simulation logs)"
echo ""
echo "Analysis results:"
echo "  - Open sensitivity_matrix.json to view metric sensitivity"
echo "  - α_r controls revenue vs. efficiency tradeoff"
echo "  - ρ controls wealth-based participation (higher = more risk-averse)"
echo ""
echo "Interpretation:"
echo "  - Higher reward → better revenue capture"
echo "  - Higher reciprocity → more cooperative community"
echo "  - Higher efficiency → better utilization"
echo ""
