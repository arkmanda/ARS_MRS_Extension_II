"""
Unified Experiment Configuration for ARS vs MRS MADDPG Comparison Study

This module defines shared hyperparameters, model types, experiment presets,
and tunable coefficients for the ARS-MRS comparison framework.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Any
import json


@dataclass
class MRSCoefficients:
    """MRS reward coefficient configuration from PDF"""
    alpha_r: float = 0.5  # Revenue vs efficiency tradeoff: [0, 1]
    rho: float = 1.5      # CRRA utility curvature: {0.5, 1.0, 1.5, 2.0}
    price_per_km: float = 1.0  # Dynamic pricing: normalized to 1.0
    detour_penalty_scale: float = 1.0  # Will auto-normalize to revenue magnitude
    
    def to_dict(self):
        return {
            'alpha_r': self.alpha_r,
            'rho': self.rho,
            'price_per_km': self.price_per_km,
            'detour_penalty_scale': self.detour_penalty_scale,
        }
    
    @classmethod
    def from_dict(cls, d):
        return cls(**d)


@dataclass
class ARSCoefficients:
    """ARS reward coefficient configuration (preserved from original)"""
    alpha: float = 0.4  # Distance vs detour balance
    detour_penalty: float = 1.5  # Applied when detour > 6
    
    def to_dict(self):
        return {
            'alpha': self.alpha,
            'detour_penalty': self.detour_penalty,
        }
    
    @classmethod
    def from_dict(cls, d):
        return cls(**d)


@dataclass
class SharedMADDPGConfig:
    """Shared MADDPG hyperparameters for both ARS and MRS"""
    # Learning rates
    learning_rate: float = 1e-4
    actor_lr_multiplier: float = 10.0
    
    # Network architecture
    actor_hidden1: int = 64
    actor_hidden2: int = 128
    critic_hidden1: int = 128
    critic_hidden2: int = 256
    
    # Optimization
    gamma: float = 0.99  # Discount factor
    tau: float = 0.01    # Polyak averaging coefficient
    reg_coef: float = 1e-4  # L2 regularization
    
    # Exploration
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay_episodes: float = 0.8  # Fraction of episodes
    
    # Replay buffer
    buffer_size: int = 600000
    batch_size: int = 256
    max_episode_len: int = 1000
    
    # Prioritized experience replay
    alpha_initial: float = 0.3  # Priority exponent start
    alpha_final: float = 1.0
    beta_initial: float = 0.3   # Importance sampling start
    beta_final: float = 1.0
    alpha_decay: float = 1e-5
    beta_decay: float = 1e-5
    min_priority: float = 1e-5
    
    def to_dict(self):
        return {
            'learning_rate': self.learning_rate,
            'actor_lr_multiplier': self.actor_lr_multiplier,
            'actor_hidden1': self.actor_hidden1,
            'actor_hidden2': self.actor_hidden2,
            'critic_hidden1': self.critic_hidden1,
            'critic_hidden2': self.critic_hidden2,
            'gamma': self.gamma,
            'tau': self.tau,
            'reg_coef': self.reg_coef,
            'epsilon_start': self.epsilon_start,
            'epsilon_min': self.epsilon_min,
            'epsilon_decay_episodes': self.epsilon_decay_episodes,
            'buffer_size': self.buffer_size,
            'batch_size': self.batch_size,
            'max_episode_len': self.max_episode_len,
            'alpha_initial': self.alpha_initial,
            'alpha_final': self.alpha_final,
            'beta_initial': self.beta_initial,
            'beta_final': self.beta_final,
            'alpha_decay': self.alpha_decay,
            'beta_decay': self.beta_decay,
            'min_priority': self.min_priority,
        }
    
    @classmethod
    def from_dict(cls, d):
        return cls(**d)


@dataclass
class DatasetConfig:
    """Dataset and environment configuration"""
    dataset_folder: str = "100_agents"  # {100_agents, 150_agents, 200_agents}
    grid_size: int = 15
    num_agents: int = 100
    initial_active_agents: int = 100
    max_capacity: int = 4  # Vehicle capacity per driver
    altruism_distribution: str = "uniform"  # {uniform, gaussian}
    altruism_mean: float = 0.5
    altruism_std: float = 0.15
    
    def to_dict(self):
        return {
            'dataset_folder': self.dataset_folder,
            'grid_size': self.grid_size,
            'num_agents': self.num_agents,
            'initial_active_agents': self.initial_active_agents,
            'max_capacity': self.max_capacity,
            'altruism_distribution': self.altruism_distribution,
            'altruism_mean': self.altruism_mean,
            'altruism_std': self.altruism_std,
        }
    
    @classmethod
    def from_dict(cls, d):
        return cls(**d)


@dataclass
class ExperimentConfig:
    """Master experiment configuration"""
    model_type: str = "ars"  # {ars, mrs}
    
    # Training parameters
    num_episodes: int = 100
    num_days: int = 1
    device: str = "gpu"  # {gpu, cpu}
    gpu_id: str = "0"
    hardware_profile: str = "auto"
    random_seed: int = 42
    
    # Model-specific coefficients
    maddpg_config: SharedMADDPGConfig = field(default_factory=SharedMADDPGConfig)
    ars_coeffs: ARSCoefficients = field(default_factory=ARSCoefficients)
    mrs_coeffs: MRSCoefficients = field(default_factory=MRSCoefficients)
    
    # Dataset configuration
    dataset_config: DatasetConfig = field(default_factory=DatasetConfig)
    
    # Output paths
    save_dir: str = "savedagents"
    results_dir: str = "results"
    log_dir: str = "logs"
    checkpoint_interval: int = 10  # Save every N days
    
    def to_dict(self):
        return {
            'model_type': self.model_type,
            'num_episodes': self.num_episodes,
            'num_days': self.num_days,
            'device': self.device,
            'gpu_id': self.gpu_id,
            'hardware_profile': self.hardware_profile,
            'random_seed': self.random_seed,
            'maddpg_config': self.maddpg_config.to_dict(),
            'ars_coeffs': self.ars_coeffs.to_dict(),
            'mrs_coeffs': self.mrs_coeffs.to_dict(),
            'dataset_config': self.dataset_config.to_dict(),
            'save_dir': self.save_dir,
            'results_dir': self.results_dir,
            'log_dir': self.log_dir,
            'checkpoint_interval': self.checkpoint_interval,
        }
    
    @classmethod
    def from_dict(cls, d):
        """Reconstruct config from dictionary"""
        cfg = cls()
        cfg.model_type = d.get('model_type', 'ars')
        cfg.num_episodes = d.get('num_episodes', 100)
        cfg.num_days = d.get('num_days', 1)
        cfg.device = d.get('device', 'gpu')
        cfg.gpu_id = d.get('gpu_id', '0')
        cfg.hardware_profile = d.get('hardware_profile', 'auto')
        cfg.random_seed = d.get('random_seed', 42)
        cfg.save_dir = d.get('save_dir', 'savedagents')
        cfg.results_dir = d.get('results_dir', 'results')
        cfg.log_dir = d.get('log_dir', 'logs')
        cfg.checkpoint_interval = d.get('checkpoint_interval', 10)
        
        if 'maddpg_config' in d:
            cfg.maddpg_config = SharedMADDPGConfig.from_dict(d['maddpg_config'])
        if 'ars_coeffs' in d:
            cfg.ars_coeffs = ARSCoefficients.from_dict(d['ars_coeffs'])
        if 'mrs_coeffs' in d:
            cfg.mrs_coeffs = MRSCoefficients.from_dict(d['mrs_coeffs'])
        if 'dataset_config' in d:
            cfg.dataset_config = DatasetConfig.from_dict(d['dataset_config'])
        
        return cfg
    
    def save_to_json(self, filepath):
        """Save configuration to JSON file"""
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"Configuration saved to {filepath}")
    
    @classmethod
    def load_from_json(cls, filepath):
        """Load configuration from JSON file"""
        with open(filepath, 'r') as f:
            d = json.load(f)
        return cls.from_dict(d)


# ==================== EXPERIMENT PRESETS ====================

def get_smoke_test_config(model_type: str = "ars") -> ExperimentConfig:
    """Quick smoke-test configuration (3 days, 10 episodes each)"""
    cfg = ExperimentConfig()
    cfg.model_type = model_type
    cfg.num_days = 3
    cfg.num_episodes = 10
    cfg.maddpg_config.buffer_size = 10000  # Smaller buffer for smoke test
    cfg.maddpg_config.batch_size = 64
    cfg.random_seed = 42
    return cfg


def get_paper_scale_config(model_type: str = "ars", dataset: str = "100_agents") -> ExperimentConfig:
    """Full paper-scale configuration (30 days, 100 episodes each)"""
    cfg = ExperimentConfig()
    cfg.model_type = model_type
    cfg.num_days = 30
    cfg.num_episodes = 100
    cfg.dataset_config.dataset_folder = dataset
    # Conservative defaults; tuned by apply_hardware_profile() in train.py
    cfg.maddpg_config.buffer_size = 200000
    cfg.maddpg_config.batch_size = 128
    cfg.random_seed = 42
    return cfg


def apply_hardware_profile(cfg: ExperimentConfig, profile: str = "auto") -> str:
    """
    Apply hardware-aware hyperparameters to balance stability and throughput.

    Profiles:
    - auto: selects gtx1650 for GPU runs, cpu_safe for CPU runs
    - gtx1650: optimized for 4GB-class GPUs and mid-range CPUs
    - high_quality: larger batches/buffer for best final paper results
    - cpu_safe: memory-safe profile for CPU-only fallback
    """
    resolved = profile.lower().strip()
    if resolved == "auto":
        resolved = "gtx1650" if cfg.device == "gpu" else "cpu_safe"

    if resolved == "gtx1650":
        # 4GB VRAM-friendly defaults for 100-agent centralized training.
        cfg.maddpg_config.buffer_size = 120000
        cfg.maddpg_config.batch_size = 64
        cfg.maddpg_config.actor_hidden1 = 64
        cfg.maddpg_config.actor_hidden2 = 128
        cfg.maddpg_config.critic_hidden1 = 128
        cfg.maddpg_config.critic_hidden2 = 256
        cfg.checkpoint_interval = 5
    elif resolved == "high_quality":
        cfg.maddpg_config.buffer_size = 300000
        cfg.maddpg_config.batch_size = 160
        cfg.checkpoint_interval = 5
    elif resolved == "cpu_safe":
        cfg.maddpg_config.buffer_size = 80000
        cfg.maddpg_config.batch_size = 64
        cfg.maddpg_config.max_episode_len = 400
        cfg.checkpoint_interval = 3
    else:
        raise ValueError(f"Unknown hardware profile: {profile}")

    return resolved


# Tunable MRS parameter study presets
def get_mrs_sensitivity_presets() -> Dict[str, MRSCoefficients]:
    """Coefficient sets for MRS sensitivity analysis"""
    return {
        "balanced": MRSCoefficients(alpha_r=0.5, rho=1.5),
        "profit_driven": MRSCoefficients(alpha_r=0.7, rho=1.5),
        "efficiency_focused": MRSCoefficients(alpha_r=0.3, rho=1.5),
        "risk_neutral": MRSCoefficients(alpha_r=0.5, rho=0.5),
        "risk_averse": MRSCoefficients(alpha_r=0.5, rho=2.0),
        "log_utility": MRSCoefficients(alpha_r=0.5, rho=1.0),
    }


if __name__ == "__main__":
    # Example: Create and save smoke test config
    smoke_ars = get_smoke_test_config("ars")
    print("Smoke Test (ARS) Config:")
    print(smoke_ars)
    
    smoke_mrs = get_smoke_test_config("mrs")
    print("\nSmoke Test (MRS) Config:")
    print(smoke_mrs)
    
    # Example: Create paper scale configs
    paper_cfg = get_paper_scale_config("ars", "100_agents")
    print("\nPaper Scale (ARS) Config:")
    print(paper_cfg)
