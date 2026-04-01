#!/bin/bash
# verify_setup.sh
# Verify environment and dependencies before running experiments
# Checks Python version, TensorFlow, datasets, etc.

set -e

echo "=========================================="
echo "ARS vs MRS Setup Verification"
echo "=========================================="
echo ""

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

PASSED=0
FAILED=0
WARNINGS=0

check_pass() {
  echo -e "${GREEN}✓${NC} $1"
  ((PASSED++))
}

check_fail() {
  echo -e "${RED}✗${NC} $1"
  ((FAILED++))
}

check_warn() {
  echo -e "${YELLOW}⚠${NC} $1"
  ((WARNINGS++))
}

# -------- PYTHON --------
echo -e "${BLUE}[1/6] Python Environment${NC}"

if command -v python3 &> /dev/null; then
  PYTHON_VERSION=$(python3 --version | awk '{print $2}')
  check_pass "Python3 installed: $PYTHON_VERSION"
else
  check_fail "Python3 not found"
fi

echo ""

# -------- PACKAGES --------
echo -e "${BLUE}[2/6] Required Packages${NC}"

PACKAGES=(
  "tensorflow"
  "numpy"
  "gym"
  "matplotlib"
  "seaborn"
  "networkx"
  "pandas"
  "argparse"
)

for pkg in "${PACKAGES[@]}"; do
  if python3 -c "import ${pkg}" 2>/dev/null; then
    VERSION=$(python3 -c "import ${pkg}; print(getattr(${pkg}, '__version__', 'unknown'))")
    check_pass "$pkg: $VERSION"
  else
    check_fail "$pkg: NOT INSTALLED"
  fi
done

echo ""

# -------- WORKSPACE STRUCTURE --------
echo -e "${BLUE}[3/6] Workspace Structure${NC}"

WORKSPACE="/home/arkajit/ARS_MRS_Fixed"
REQUIRED_DIRS=(
  "env"
  "models"
  "objectives"
  "metrics"
  "social_cohesion"
  "utils"
  "dataset"
  "savedagents"
  "results"
)

for dir in "${REQUIRED_DIRS[@]}"; do
  if [ -d "$WORKSPACE/$dir" ]; then
    check_pass "Directory exists: $dir/"
  else
    check_fail "Directory missing: $dir/"
  fi
done

echo ""

# -------- CORE FILES --------
echo -e "${BLUE}[4/6] Core Files${NC}"

REQUIRED_FILES=(
  "config.py"
  "train.py"
  "simulation.py"
  "visualization.py"
  "requirements.txt"
  "README.md"
  "env/env.py"
  "models/maddpg.py"
  "objectives/ars_reward.py"
  "objectives/mrs_reward.py"
  "metrics/mobility_metrics.py"
  "social_cohesion/network_analysis.py"
)

for file in "${REQUIRED_FILES[@]}"; do
  if [ -f "$WORKSPACE/$file" ]; then
    LINES=$(wc -l < "$WORKSPACE/$file")
    check_pass "File exists: $file ($LINES lines)"
  else
    check_fail "File missing: $file"
  fi
done

echo ""

# -------- DATASETS --------
echo -e "${BLUE}[5/6] Datasets${NC}"

DATASETS=(
  "100_agents"
  "150_agents"
  "200_agents"
)

for ds in "${DATASETS[@]}"; do
  if [ -d "$WORKSPACE/dataset/$ds" ]; then
    FILES=$(find "$WORKSPACE/dataset/$ds" -type f | wc -l)
    check_pass "Dataset: $ds ($FILES files)"
  else
    check_warn "Dataset missing: $ds (can be generated separately)"
  fi
done

echo ""

# -------- GPU --------
echo -e "${BLUE}[6/6] GPU Support${NC}"

if command -v nvidia-smi &> /dev/null; then
  GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
  check_pass "NVIDIA GPU detected: $GPU_COUNT GPU(s)"
  
  # Check CUDA version
  CUDA_VERSION=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
  check_pass "GPU compute capability: $CUDA_VERSION"
else
  check_warn "No NVIDIA GPU detected. Training will use CPU (slower)."
fi

# Check TensorFlow GPU support
if python3 -c "import tensorflow as tf; print(len(tf.config.list_physical_devices('GPU')) > 0)" | grep -q "True"; then
  check_pass "TensorFlow GPU support: ENABLED"
else
  check_warn "TensorFlow GPU support: NOT DETECTED (CPU mode)"
fi

echo ""
echo "=========================================="
echo "Verification Summary"
echo "=========================================="
echo -e "  ${GREEN}Passed${NC}:  $PASSED"
echo -e "  ${RED}Failed${NC}:  $FAILED"
echo -e "  ${YELLOW}Warnings${NC}: $WARNINGS"
echo ""

if [ "$FAILED" -eq 0 ]; then
  echo -e "${GREEN}✓ All checks passed! Ready to run experiments.${NC}"
  echo ""
  echo "Quick start:"
  echo "  Smoke test (10 min):  bash run_smoke_test.sh"
  echo "  Full run (24-48 hrs): bash run_full_experiment.sh"
  echo "  Custom run:           bash run_single_experiment.sh mrs 0.5 1.5"
  echo ""
  exit 0
else
  echo -e "${RED}✗ Some checks failed. Please fix issues before running.${NC}"
  echo ""
  echo "Troubleshooting:"
  echo "  1. Install missing packages: pip install -r requirements.txt"
  echo "  2. Create missing directories: mkdir -p env models objectives ..."
  echo "  3. Ensure Python 3.8+ installed"
  echo ""
  exit 1
fi
