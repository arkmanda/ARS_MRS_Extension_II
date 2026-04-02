# ARS vs MRS MADDPG Comparison

A unified pipeline comparing **Altruistic Ride-Sharing (ARS)** with **Monetary Ride-Sharing (MRS)** using MADDPG learning.

Features:

- Train both ARS and MRS models from scratch
- Run simulations on trained models
- Generate comparison plots and metrics
- Complete metrics: mobility, efficiency, fairness, stability, social cohesion

## Directory

```
├── dataset/                # NYC TLC Data
├── env/                    # Environment and agents
├── models/                 # MADDPG neural networks
├── objectives/             # Reward functions (ARS vs MRS)
├── metrics/                # Evaluation metrics
├── social_cohesion/        # Network analysis
├── utils/                  # Replay buffer etc for MADDPG
├── config.py               # Experiment configuration
├── train.py                # Training entry point
├── simulation.py           # Evaluation/inference
├── visualization.py        # Generate plots
├── advanced_metrics.py     # Advanced metrics (Gini, Lorenz)
├── run_resilient_pipeline.sh    # Full pipeline: train → simulate → plot
├── run_post_training.sh         # Simulation + plot only
└── requirements.txt
```

## Setup

```bash
# Create virtual environment
conda create -n ars_mrs python=3.10
conda activate ars_mrs

# Install dependencies
pip install -r requirements.txt
```

## Quick Start: Generate Plots

### Option A: Full Pipeline (Train + Simulate + Plot)

```bash
./run_resilient_pipeline.sh
```

This will:
1. Train ARS and MRS models (10 days each)
2. Run simulations
3. Generate all plots and metrics

**Output**: `results/paper_scale_cpu/plots/` with all figures and tables

### Option B: Simulation + Plots Only (Use Pre-trained Models)

```bash
./run_post_training.sh
```

This assumes trained checkpoints exist in `savedagents/`. Outputs all plots without retraining.

## Training Only

```bash
# Train ARS model
python train.py --model ars --preset paper-scale --days 10 --episodes 100 \
  --dataset 100_agents --device gpu --seed 42

# Train MRS model  
python train.py --model mrs --preset paper-scale --days 10 --episodes 100 \
  --dataset 100_agents --alpha-r 0.5 --rho 1.5 --device gpu --seed 42
```
