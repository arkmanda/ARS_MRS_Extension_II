#!/bin/bash
# launch_experiments.sh
# Interactive launcher for ARS vs MRS experiments
# Simple menu-driven interface for running various experiment presets

set -e

WORKSPACE="/home/arkajit/ARS_MRS_Fixed"
cd "$WORKSPACE"

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'

show_menu() {
  echo ""
  echo "=========================================="
  echo -e "${BLUE}ARS vs MRS Experiment Launcher${NC}"
  echo "=========================================="
  echo ""
  echo "Select experiment:"
  echo ""
  echo "  1) Verify Setup (5 min)          - Check environment & dependencies"
  echo "  2) Smoke Test (10-15 min)        - Quick 3-day validation"
  echo "  3) Full Experiment (24-48 hrs)   - 10-day train + 100-day simulation"
  echo "  4) Custom Single Run             - Run custom ARS/MRS configuration"
  echo "  5) MRS Sensitivity (vary params) - Grid search over α_r and ρ"
  echo "  6) View Results                  - Analyze existing outputs"
  echo ""
  echo "  0) Exit"
  echo ""
}

run_verify_setup() {
  echo -e "${YELLOW}Running setup verification...${NC}"
  echo ""
  bash verify_setup.sh
}

run_smoke_test() {
  echo -e "${YELLOW}Starting smoke test...${NC}"
  echo "This will train ARS and MRS on 3 days with 10 episodes each."
  echo "Expected time: 10-15 minutes"
  echo ""
  read -p "Continue? (y/n) " -n 1 -r
  echo
  if [[ $REPLY =~ ^[Yy]$ ]]; then
    bash run_smoke_test.sh
  else
    echo "Cancelled."
  fi
}

run_full_experiment() {
  echo -e "${YELLOW}Starting full experiment...${NC}"
  echo "This will train ARS and MRS on 10 days with 100 episodes each, then simulate 100 days."
  echo "Expected time: 24-48 hours (GPU dependent)"
  echo ""
  echo "Options:"
  read -p "  Dataset (100_agents/150_agents/200_agents) [$DATASET]: " input
  DATASET="${input:-100_agents}"
  
  read -p "  Continue? (y/n) " -n 1 -r
  echo
  if [[ $REPLY =~ ^[Yy]$ ]]; then
    bash run_full_experiment.sh "$DATASET" 42
  else
    echo "Cancelled."
  fi
}

run_custom() {
  echo -e "${YELLOW}Custom Run Setup${NC}"
  echo ""
  
  echo "Select model:"
  echo "  1) ARS (Altruistic Ride-Sharing)"
  echo "  2) MRS (Monetary Ride-Sharing)"
  read -p "Choice (1-2): " model_choice
  
  if [ "$model_choice" = "1" ]; then
    MODEL="ars"
  elif [ "$model_choice" = "2" ]; then
    MODEL="mrs"
  else
    echo "Invalid choice."
    return
  fi
  
  if [ "$MODEL" = "mrs" ]; then
    read -p "  α_r (revenue weight, 0-1) [0.5]: " alpha_r
    alpha_r="${alpha_r:-0.5}"
    
    read -p "  ρ (risk aversion, options: 0.5, 1.0, 1.5, 2.0) [1.5]: " rho
    rho="${rho:-1.5}"
  else
    alpha_r="N/A"
    rho="N/A"
  fi
  
  read -p "  Number of days [3]: " num_days
  num_days="${num_days:-3}"
  
  read -p "  Episodes per day [10]: " episodes
  episodes="${episodes:-10}"
  
  echo ""
  echo -e "${BLUE}Configuration:${NC}"
  echo "  Model: $MODEL"
  [ "$MODEL" = "mrs" ] && echo "  α_r: $alpha_r, ρ: $rho"
  echo "  Duration: $num_days days, $episodes episodes/day"
  echo ""
  
  read -p "Run experiment? (y/n) " -n 1 -r
  echo
  if [[ $REPLY =~ ^[Yy]$ ]]; then
    if [ "$MODEL" = "mrs" ]; then
      bash run_single_experiment.sh "$MODEL" "$alpha_r" "$rho" "$num_days" "$episodes"
    else
      bash run_single_experiment.sh "$MODEL" 0.4 0.0 "$num_days" "$episodes"
    fi
  else
    echo "Cancelled."
  fi
}

run_sensitivity() {
  echo -e "${YELLOW}MRS Sensitivity Analysis${NC}"
  echo "Grid search over α_r ∈ {0.3, 0.5, 0.7} and ρ ∈ {0.5, 1.0, 1.5, 2.0}"
  echo "Total runs: 12 (faster with smoke preset)"
  echo ""
  
  read -p "Use smoke preset (fast) or paper-scale (thorough)? (smoke/paper): " preset
  preset="${preset:-smoke}"
  
  read -p "Continue? (y/n) " -n 1 -r
  echo
  if [[ $REPLY =~ ^[Yy]$ ]]; then
    bash run_mrs_sensitivity.sh "100_agents" "$preset"
  else
    echo "Cancelled."
  fi
}

view_results() {
  echo -e "${YELLOW}View Results${NC}"
  echo ""
  
  if [ -d "results" ]; then
    echo "Available result directories:"
    ls -d results/*/ 2>/dev/null | while read dir; do
      echo "  - $(basename $dir)"
    done
    echo ""
    
    read -p "Enter directory name to view: " result_dir
    if [ -d "results/$result_dir" ]; then
      echo ""
      echo "Files in results/$result_dir:"
      ls -lh "results/$result_dir/" 2>/dev/null | tail -15
      echo ""
      
      # Look for JSON results
      json_files=$(find "results/$result_dir" -name "*.json" -type f)
      if [ -n "$json_files" ]; then
        echo "JSON result files found:"
        echo "$json_files"
        echo ""
        read -p "View contents of a file? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
          read -p "Enter filename: " filename
          if [ -f "results/$result_dir/$filename" ]; then
            echo ""
            python3 -m json.tool "results/$result_dir/$filename" | head -50
            echo "..."
          fi
        fi
      fi
      
      # Look for plots
      png_files=$(find "results/$result_dir" -name "*.png" -type f)
      if [ -n "$png_files" ]; then
        echo ""
        echo "Plot files found:"
        echo "$png_files"
      fi
    else
      echo "Directory not found: results/$result_dir"
    fi
  else
    echo "No results directory found."
  fi
}

# -------- MAIN LOOP --------
while true; do
  show_menu
  
  read -p "Enter choice (0-6): " choice
  echo ""
  
  case $choice in
    0)
      echo "Exiting launcher."
      exit 0
      ;;
    1)
      run_verify_setup
      ;;
    2)
      run_smoke_test
      ;;
    3)
      run_full_experiment
      ;;
    4)
      run_custom
      ;;
    5)
      run_sensitivity
      ;;
    6)
      view_results
      ;;
    *)
      echo -e "${RED}Invalid choice. Please enter 0-6.${NC}"
      ;;
  esac
  
  echo ""
  read -p "Press Enter to continue..."
done
