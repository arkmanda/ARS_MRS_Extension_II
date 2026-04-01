#!/usr/bin/env python3
"""
Unified Training Pipeline for ARS vs MRS MADDPG Comparison

This module provides a single entry point for training both ARS and MRS models
with identical infrastructure but different reward objectives.

Usage:
    python train.py --model ars --preset smoke
    python train.py --model mrs --preset paper-scale --dataset 100_agents
"""

import argparse
import os
import sys
import time
import random
import json
import re
import numpy as np
import tensorflow as tf
from datetime import datetime, timezone
import pickle

# Import essential modules
from env.env import Env
from models.maddpg import MADDPGAgentTrainer
from utils.prioritized_replaybuffer import CentralizedReplayBuffer
from config import (
    ExperimentConfig,
    get_smoke_test_config,
    get_paper_scale_config,
    apply_hardware_profile,
)
from objectives.reward_interface import ObjectiveFactory


def parse_train_args():
    """Parse command line arguments for training"""
    parser = argparse.ArgumentParser("ARS vs MRS MADDPG Unified Training")
    
    # Model selection
    parser.add_argument("--model", type=str, choices=["ars", "mrs"], required=True,
                       help="Model to train: 'ars' (altruistic) or 'mrs' (monetary)")
    
    # Experiment preset
    parser.add_argument("--preset", type=str, choices=["smoke", "paper-scale"], default="smoke",
                       help="Experiment preset: 'smoke' (quick test) or 'paper-scale' (full)")
    
    # Override preset with explicit parameters
    parser.add_argument("--dataset", type=str, default=None,
                       choices=["100_agents", "150_agents", "200_agents"],
                       help="Dataset to use (overrides preset)")
    parser.add_argument("--days", type=int, default=None,
                       help="Number of training days (overrides preset)")
    parser.add_argument("--episodes", type=int, default=None,
                       help="Episodes per day (overrides preset)")
    parser.add_argument("--max-episode-len", type=int, default=None,
                       help="Maximum environment steps per episode (overrides preset)")
    parser.add_argument("--enable-birth-death", action="store_true", default=False,
                       help="Enable dynamic birth-death population process during training")
    parser.add_argument("--initial-active-agents", type=int, default=None,
                       help="Initial active agents when birth-death is enabled")
    
    # MRS-specific parameters
    parser.add_argument("--alpha-r", type=float, default=None,
                       help="MRS revenue weight (0-1), default 0.5")
    parser.add_argument("--rho", type=float, default=None,
                       choices=[0.5, 1.0, 1.5, 2.0],
                       help="MRS CRRA curvature, default 1.5")
    
    # Hardware
    parser.add_argument("--device", type=str, choices=["gpu", "cpu"], default="gpu",
                       help="Device to use for training")
    parser.add_argument("--gpu-id", type=str, default="0",
                       help="GPU ID(s) to use")
    parser.add_argument("--hardware-profile", type=str,
                       choices=["auto", "gtx1650", "high_quality", "cpu_safe"],
                       default="auto",
                       help="Hardware-aware hyperparameter profile")
    
    # Checkpointing and output
    parser.add_argument("--save-dir", type=str, default="savedagents",
                       help="Directory to save trained models")
    parser.add_argument("--results-dir", type=str, default="results",
                       help="Directory for results and logs")
    parser.add_argument("--load-checkpoint", type=str, default=None,
                       help="Load model from checkpoint")
    parser.add_argument("--resume-latest", action="store_true", default=False,
                       help="Resume from latest checkpoint for this model in save-dir")
    parser.add_argument("--checkpoint-interval", type=int, default=None,
                       help="Save model checkpoint every N days (overrides preset)")
    
    # Reproducibility
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")
    
    return parser.parse_args()


def configure_tensorflow(args):
    """Configure TensorFlow device settings"""
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        print("Using CPU for training")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"Using GPU(s): {args.gpu_id}")
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        else:
            print("No GPU available, falling back to CPU")


def set_random_seeds(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def create_config(args) -> ExperimentConfig:
    """
    Create experiment config from command line args.
    
    Applies preset first, then overrides with explicit args.
    """
    if args.preset == "smoke":
        config = get_smoke_test_config(args.model)
    else:  # paper-scale
        dataset = args.dataset if args.dataset else "100_agents"
        config = get_paper_scale_config(args.model, dataset)
    
    # Apply command-line overrides
    if args.dataset:
        config.dataset_config.dataset_folder = args.dataset
    if args.days:
        config.num_days = args.days
    if args.episodes:
        config.num_episodes = args.episodes
    if args.max_episode_len:
        config.maddpg_config.max_episode_len = max(1, int(args.max_episode_len))
    if args.initial_active_agents is not None:
        config.dataset_config.initial_active_agents = args.initial_active_agents
    
    # MRS-specific overrides
    if args.model == "mrs":
        if args.alpha_r is not None:
            config.mrs_coeffs.alpha_r = args.alpha_r
        if args.rho is not None:
            config.mrs_coeffs.rho = args.rho
    
    # Set hardware and paths
    config.device = args.device
    config.gpu_id = args.gpu_id
    config.save_dir = args.save_dir
    config.results_dir = args.results_dir
    config.random_seed = args.seed

    # Apply hardware-aware profile after device is set.
    resolved_profile = apply_hardware_profile(config, args.hardware_profile)
    config.hardware_profile = resolved_profile

    # Keep explicit checkpoint policy from CLI even if hardware profile mutates defaults.
    if args.checkpoint_interval is not None:
        config.checkpoint_interval = max(1, int(args.checkpoint_interval))
    
    # Ensure output directories exist
    os.makedirs(config.save_dir, exist_ok=True)
    os.makedirs(config.results_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)
    
    return config


def get_trainers(env, config, centralized_buffer):
    """Create MADDPG trainers for all agents"""
    obs_shape_n = [env.observation_space().shape[0] for _ in range(env.numAgents)]
    act_space_n = [env.action_space() for _ in range(env.numAgents)]
    
    # Create args-like object with device and MADDPG config
    trainer_args = argparse.Namespace(
        device=config.device,
        gpu_id=config.gpu_id,
        learning_rate=config.maddpg_config.learning_rate,
        actor_lr=config.maddpg_config.actor_lr_multiplier,
        actor_hidden1=config.maddpg_config.actor_hidden1,
        actor_hidden2=config.maddpg_config.actor_hidden2,
        critic_hidden1=config.maddpg_config.critic_hidden1,
        critic_hidden2=config.maddpg_config.critic_hidden2,
        batch_size=config.maddpg_config.batch_size,
        max_episode_len=config.maddpg_config.max_episode_len,
        gamma=config.maddpg_config.gamma,
        tau=config.maddpg_config.tau,
        reg_coef=config.maddpg_config.reg_coef,
    )
    
    trainers = []
    for i in range(env.numAgents):
        trainer = MADDPGAgentTrainer(
            name=f"agent_{i}",
            learning_rate=config.maddpg_config.learning_rate,
            obs_shape_n=obs_shape_n,
            act_space_n=act_space_n,
            centralized_buffer=centralized_buffer,
            agent_index=i,
            args=trainer_args,
            local_q_func=False
        )
        trainers.append(trainer)
    
    return trainers


def create_arglist_compat(config):
    """
    Create arglist-compatible namespace for backward compatibility with original MADDPG code.
    
    The original trainer expects an args namespace with specific attributes.
    """
    ns = argparse.Namespace()
    
    # MADDPG hyperparams
    ns.lr = config.maddpg_config.learning_rate
    ns.actor_lr = config.maddpg_config.actor_lr_multiplier
    ns.gamma = config.maddpg_config.gamma
    ns.tau = config.maddpg_config.tau
    ns.reg_coef = config.maddpg_config.reg_coef
    
    ns.actor_hidden1 = config.maddpg_config.actor_hidden1
    ns.actor_hidden2 = config.maddpg_config.actor_hidden2
    ns.critic_hidden1 = config.maddpg_config.critic_hidden1
    ns.critic_hidden2 = config.maddpg_config.critic_hidden2
    
    ns.epsilon_start = config.maddpg_config.epsilon_start
    ns.epsilon_min = config.maddpg_config.epsilon_min
    ns.epsilon_decay_episodes = config.maddpg_config.epsilon_decay_episodes
    
    ns.buffer_size = config.maddpg_config.buffer_size
    ns.batch_size = config.maddpg_config.batch_size
    ns.max_episode_len = config.maddpg_config.max_episode_len
    
    ns.alpha_initial = config.maddpg_config.alpha_initial
    ns.alpha_final = config.maddpg_config.alpha_final
    ns.beta_initial = config.maddpg_config.beta_initial
    ns.beta_final = config.maddpg_config.beta_final
    ns.alpha_decay = config.maddpg_config.alpha_decay
    ns.beta_decay = config.maddpg_config.beta_decay
    ns.min_priority = config.maddpg_config.min_priority
    
    # Misc
    ns.device = config.device
    ns.save_dir = config.save_dir
    ns.log_dir = config.log_dir
    
    return ns


def save_checkpoint(trainers, config, day, model_type):
    """Save model checkpoint"""
    checkpoint_dir = os.path.join(config.save_dir, model_type)
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    weights_dict = {}
    for i, trainer in enumerate(trainers):
        weights_dict[f"agent_{i}_actor_weights"] = trainer.actor.get_weights()
        weights_dict[f"agent_{i}_critic_weights"] = trainer.critic.get_weights()
        weights_dict[f"agent_{i}_actor_target_weights"] = trainer.actor_target.get_weights()
        weights_dict[f"agent_{i}_critic_target_weights"] = trainer.critic_target.get_weights()
    
    checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_day_{day}.pkl")
    temp_checkpoint_path = checkpoint_path + ".tmp"
    with open(temp_checkpoint_path, "wb") as f:
        pickle.dump(weights_dict, f)
    os.replace(temp_checkpoint_path, checkpoint_path)
    
    print(f"[✓] Checkpoint saved to {checkpoint_path}")
    return checkpoint_path


def load_checkpoint(trainers, checkpoint_path):
    """Load model checkpoint"""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    with open(checkpoint_path, "rb") as f:
        weights_dict = pickle.load(f)
    
    for i, trainer in enumerate(trainers):
        trainer.actor.set_weights(weights_dict[f"agent_{i}_actor_weights"])
        trainer.critic.set_weights(weights_dict[f"agent_{i}_critic_weights"])
        trainer.actor_target.set_weights(weights_dict[f"agent_{i}_actor_target_weights"])
        trainer.critic_target.set_weights(weights_dict[f"agent_{i}_critic_target_weights"])
    
    print(f"[✓] Checkpoint loaded from {checkpoint_path}")


def find_latest_checkpoint(save_dir: str, model_type: str, max_day: int = None):
    """Find latest day checkpoint for model. Returns (path, day) or (None, 0)."""
    checkpoint_dir = os.path.join(save_dir, model_type)
    if not os.path.isdir(checkpoint_dir):
        return None, 0

    pattern = re.compile(r"^checkpoint_day_(\d+)\.pkl$")
    best_day = 0
    best_path = None

    for filename in os.listdir(checkpoint_dir):
        match = pattern.match(filename)
        if not match:
            continue
        day = int(match.group(1))
        if max_day is not None and day > max_day:
            continue
        if day > best_day:
            best_day = day
            best_path = os.path.join(checkpoint_dir, filename)

    return best_path, best_day


def load_existing_metrics(results_dir: str, model_type: str):
    """Load existing per-day metrics if present and valid JSON list."""
    metrics_path = os.path.join(results_dir, f"training_metrics_{model_type}.json")
    if not os.path.exists(metrics_path):
        return []

    try:
        with open(metrics_path, "r") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
    except Exception as exc:
        print(f"[!] Warning: could not load existing metrics from {metrics_path}: {exc}")

    return []


def append_run_status(results_dir: str, message: str):
    """Append a timestamped progress line to RUN_STATUS.txt in results directory."""
    status_path = os.path.join(results_dir, "RUN_STATUS.txt")
    timestamp = datetime.now(timezone.utc).strftime("%a %b %d %H:%M:%S UTC %Y")
    with open(status_path, "a") as f:
        f.write(f"{message} {timestamp}\n")


def generate_action_masks(env, state, infos):
    """Generate valid-action masks for all agents (ARS_Original-style)."""
    action_masks = np.zeros((env.numAgents, env.numAgents + 1), dtype=np.float32)
    for i, _ in enumerate(env.agents):
        if infos[i] == 1:
            nearby_grid = np.array(state[i][3:], dtype=np.int32)
            nearby_rider_ids = nearby_grid[nearby_grid != -1]
            valid_actions = np.concatenate((nearby_rider_ids, [env.numAgents]))
            action_masks[i][valid_actions] = 1.0
    return action_masks


def train_one_day(env, trainers, objective, config, day: int, enable_birth_death: bool = False):
    """
    Train all agents for one day.
    
    Args:
        env: Environment instance
        trainers: List of MADDPG trainers
        objective: Reward objective (ARS or MRS)
        config: Experiment configuration
        day: Current day number
        
    Returns:
        Dictionary of training metrics for this day
    """
    print(f"\n{'='*60}")
    print(f"Day {day}/{config.num_days}")
    print(f"{'='*60}")
    print(f"Using objective: {objective.get_name()}")
    env.objective = objective
    
    # Reset environment for new day
    env.reset_day(day, enable_birth_death=enable_birth_death)
    
    episode_metrics = []
    epsilon = config.maddpg_config.epsilon_start
    min_epsilon = config.maddpg_config.epsilon_min
    decay_end = int(config.num_episodes * config.maddpg_config.epsilon_decay_episodes)
    centralized_buffer = trainers[0].replay_buffer
    
    for episode in range(config.num_episodes):
        state, info = env.reset(enable_dropout=False, enable_birth_death=enable_birth_death)
        done = False
        step = 0
        episode_reward = np.zeros(env.numAgents)
        is_evaluation = (episode == config.num_episodes - 1)

        if is_evaluation:
            epsilon = 0.0
        elif episode <= decay_end and decay_end > 0:
            epsilon = 1.0 - (episode / decay_end) * (1.0 - min_epsilon)
            epsilon = max(min_epsilon, epsilon)
        else:
            epsilon = min_epsilon
        
        while not done and step < config.maddpg_config.max_episode_len:
            action_masks = generate_action_masks(env, state, info)
            
            actions = []
            num_valid_actions = np.zeros(env.numAgents, dtype=np.int32)
            for i, trainer in enumerate(trainers):
                if info[i] == 1:
                    valid_actions = np.where(action_masks[i] > 0)[0]
                    num_valid_actions[i] = len(valid_actions)

                    if np.random.random() < epsilon and not is_evaluation:
                        action = np.random.choice(valid_actions)
                    else:
                        action_probs = trainer._get_action_body(
                            np.array(state[i], dtype=np.int32),
                            np.array(action_masks[i], dtype=np.int32)
                        )
                        action = int(np.argmax(action_probs))
                else:
                    action = env.numAgents
                actions.append(action)
            
            state_action_masks = generate_action_masks(env, state, info)
            next_state, rewards, done, info = env.step(np.array(actions))
            next_state_action_masks = generate_action_masks(env, next_state, info)
            episode_reward += rewards

            if not is_evaluation:
                one_hot_actions = np.zeros((len(actions), env.numAgents + 1), dtype=np.int32)
                for i, action in enumerate(actions):
                    one_hot_actions[i][action] = 1

                infos_reshaped = np.reshape(info, [-1, 1]).astype(np.float32)
                masked_state = np.array(state, dtype=np.float32) * infos_reshaped
                masked_actions = one_hot_actions.astype(np.float32) * infos_reshaped
                masked_next_state = np.array(next_state, dtype=np.float32) * infos_reshaped

                if np.any(num_valid_actions > 1):
                    centralized_buffer.add(
                        masked_state,
                        masked_actions,
                        rewards,
                        masked_next_state,
                        done,
                        info,
                        state_action_masks,
                        next_state_action_masks,
                    )
            
            # Store in replay buffer (simplified for now)
            # In full implementation, would apply objective reward transformation here
            
            state = next_state
            step += 1
            
            if step % 100 == 0:
                print(f"  Episode {episode}, Step {step}: avg_reward={np.mean(episode_reward):.3f}")

        if not done and step >= config.maddpg_config.max_episode_len:
            print(
                f"  [Guard] Episode {episode} reached step cap "
                f"({config.maddpg_config.max_episode_len}) before termination"
            )
        
        centralized_buffer.update_alpha_beta(episode, max_episodes=config.num_episodes)

        if not is_evaluation and len(centralized_buffer) >= config.maddpg_config.batch_size:
            gradients_dict_list = []
            for agent_id, trainer in enumerate(trainers):
                if info[agent_id] == 1:
                    gradients_dict = trainer.compute_gradients(trainers, step)
                    gradients_dict_list.append((agent_id, gradients_dict))

            for agent_id, gradients_dict in gradients_dict_list:
                trainers[agent_id].apply_gradients(gradients_dict)

        # Monitoring helpers: global averages can look like 0.0000 because most
        # agents are riders/dropouts with zero reward in a given episode.
        active_driver_indices = [
            idx for idx, agent_id in enumerate(env.agents)
            if env.agent_role.get(agent_id, '') == 'driver'
        ]
        active_driver_avg_reward = (
            float(np.mean(episode_reward[active_driver_indices]))
            if active_driver_indices else 0.0
        )
        nonzero_reward_agents = int(np.count_nonzero(np.abs(episode_reward) > 1e-9))

        episode_metrics.append({
            'episode': episode,
            'total_reward': float(np.sum(episode_reward)),
            'avg_reward': float(np.mean(episode_reward)),
            'active_driver_avg_reward': active_driver_avg_reward,
            'nonzero_reward_agents': nonzero_reward_agents,
            'active_driver_count': len(active_driver_indices),
            'epsilon': epsilon,
            'evaluation': bool(is_evaluation),
        })
        
        if (episode + 1) % 10 == 0:
            print(
                f"  [E{episode+1}/{config.num_episodes}] "
                f"Avg reward(all): {np.mean(episode_reward):.4f} | "
                f"Avg reward(active drivers): {active_driver_avg_reward:.4f} | "
                f"nonzero agents: {nonzero_reward_agents}/{env.numAgents}"
            )
    
    # Update objective trajectory metrics
    objective.update_trajectory_metrics(episode=config.num_episodes)
    
    # Get summary statistics
    day_metrics = {
        'day': day,
        'num_episodes': config.num_episodes,
        'objective': objective.get_name(),
        'coefficients': objective.get_coefficients(),
        'episode_metrics': episode_metrics,
    }
    
    # Add objective-specific metrics
    if hasattr(objective, 'get_reward_logs_summary'):
        day_metrics['reward_summary'] = objective.get_reward_logs_summary()
    if hasattr(objective, 'get_wealth_statistics'):
        day_metrics['wealth_stats'] = objective.get_wealth_statistics()
    
    return day_metrics


def main():
    """Main training entry point"""
    args = parse_train_args()
    
    # Setup
    configure_tensorflow(args)
    set_random_seeds(args.seed)
    config = create_config(args)
    
    print(f"\n{'='*60}")
    print(f"ARS vs MRS MADDPG Training")
    print(f"{'='*60}")
    print(f"Model: {config.model_type.upper()}")
    print(f"Preset: {args.preset}")
    print(f"Dataset: {config.dataset_config.dataset_folder}")
    print(f"Days: {config.num_days}, Episodes per day: {config.num_episodes}")
    print(f"Device: {config.device}")
    print(f"Hardware profile: {getattr(config, 'hardware_profile', 'auto')}")
    print(f"Replay buffer: {config.maddpg_config.buffer_size}")
    print(f"Batch size: {config.maddpg_config.batch_size}")
    print(f"Birth-Death: {'enabled' if args.enable_birth_death else 'disabled'}")
    if args.enable_birth_death:
        print(f"Initial active agents: {config.dataset_config.initial_active_agents}")
    append_run_status(config.results_dir, f"TRAIN_START {config.model_type.upper()}")
    
    # Initialize environment
    env = Env(
        height=config.dataset_config.grid_size,
        width=config.dataset_config.grid_size,
        numAgents=config.dataset_config.num_agents,
        dataset_folder=config.dataset_config.dataset_folder,
        initial_active_agents=config.dataset_config.initial_active_agents,
        altruism_distribution=config.dataset_config.altruism_distribution,
        altruism_mean=config.dataset_config.altruism_mean,
        altruism_std=config.dataset_config.altruism_std,
        total_days=config.num_days,
        population_mode=config.model_type,
    )
    
    # Create replay buffer
    centralized_buffer = CentralizedReplayBuffer(
        num_agents=env.numAgents,
        state_dim=env.observation_space().shape[0],
        action_dim=env.action_space().n,
        max_size=config.maddpg_config.buffer_size,
        alpha_initial=config.maddpg_config.alpha_initial,
        alpha_final=config.maddpg_config.alpha_final,
        beta_initial=config.maddpg_config.beta_initial,
        beta_final=config.maddpg_config.beta_final,
    )
    
    # Create trainers
    print("[*] Creating MADDPG trainers...")
    arglist_compat = create_arglist_compat(config)  # For backward compatibility
    trainers = get_trainers(env, config, centralized_buffer)
    print(f"[✓] Created {len(trainers)} trainers")
    
    # Create objective
    print(f"[*] Creating {config.model_type.upper()} objective...")
    objective = ObjectiveFactory.create(config.model_type, env, config)
    print(f"[✓] Objective: {objective.get_name()}")
    print(f"    Coefficients: {objective.get_coefficients()}")
    
    # Optional checkpoint resume
    resume_start_day = 1
    if args.resume_latest:
        search_max_day = None
        resumed = False

        while True:
            latest_path, latest_day = find_latest_checkpoint(
                config.save_dir,
                config.model_type,
                max_day=search_max_day,
            )
            if not (latest_path and latest_day > 0):
                break

            try:
                load_checkpoint(trainers, latest_path)
                resume_start_day = latest_day + 1
                append_run_status(
                    config.results_dir,
                    f"TRAIN_RESUME {config.model_type.upper()} from_day={latest_day} checkpoint={os.path.basename(latest_path)}"
                )
                print(f"[✓] Resuming {config.model_type.upper()} from day {latest_day + 1}")
                resumed = True
                break
            except Exception as exc:
                print(f"[!] Skipping invalid checkpoint {latest_path}: {exc}")
                append_run_status(
                    config.results_dir,
                    f"TRAIN_RESUME_SKIP {config.model_type.upper()} checkpoint={os.path.basename(latest_path)} reason={type(exc).__name__}"
                )
                search_max_day = latest_day - 1

        if not resumed:
            print(f"[i] No valid checkpoint found for {config.model_type.upper()}, starting from day 1")

    if args.load_checkpoint:
        # Explicit checkpoint takes precedence over auto-resume.
        load_checkpoint(trainers, args.load_checkpoint)
        checkpoint_name = os.path.basename(args.load_checkpoint)
        day_match = re.search(r"checkpoint_day_(\d+)\.pkl$", checkpoint_name)
        if day_match:
            resume_start_day = int(day_match.group(1)) + 1
        append_run_status(
            config.results_dir,
            f"TRAIN_RESUME {config.model_type.upper()} from_checkpoint={checkpoint_name}"
        )

    # Training loop
    all_training_metrics = load_existing_metrics(config.results_dir, config.model_type) if resume_start_day > 1 else []
    start_time = time.time()

    if resume_start_day > config.num_days:
        print(f"[i] {config.model_type.upper()} already has checkpoint at/after target day ({config.num_days}). Skipping training loop.")

    if resume_start_day > 1:
        # Rebuild day-wise environment state (roles/agent objects) required by reset_day(day>1).
        # This is needed when resuming from checkpoints in dynamic population modes.
        print(f"[*] Reconstructing environment state through day {resume_start_day - 1}...")
        for replay_day in range(1, resume_start_day):
            env.reset_day(replay_day, enable_birth_death=args.enable_birth_death)
        print(f"[✓] Environment state reconstructed for resume at day {resume_start_day}")

    for day in range(resume_start_day, config.num_days + 1):
        day_metrics = train_one_day(
            env,
            trainers,
            objective,
            config,
            day,
            enable_birth_death=args.enable_birth_death,
        )
        all_training_metrics.append(day_metrics)

        last_avg_reward = 0.0
        if day_metrics.get('episode_metrics'):
            last_avg_reward = day_metrics['episode_metrics'][-1].get('avg_reward', 0.0)
        append_run_status(
            config.results_dir,
            f"TRAIN_DAY {config.model_type.upper()} day={day}/{config.num_days} episodes={config.num_episodes} last_avg_reward={last_avg_reward:.4f}"
        )
        
        # Checkpoint every N days
        if day % config.checkpoint_interval == 0 or day == config.num_days:
            save_checkpoint(trainers, config, day, config.model_type)
    
    # Final summary
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"{'='*60}")
    print(f"Total time: {elapsed/3600:.2f} hours ({elapsed/60:.1f} minutes)")
    print(f"Days completed: {config.num_days}")
    print(f"Total episodes: {config.num_days * config.num_episodes}")
    
    # Save training metrics
    metrics_path = os.path.join(config.results_dir, f"training_metrics_{config.model_type}.json")
    with open(metrics_path, "w") as f:
        json.dump(all_training_metrics, f, indent=2, default=str)
    print(f"[✓] Training metrics saved to {metrics_path}")
    
    # Save final config
    config_path = os.path.join(config.results_dir, f"config_{config.model_type}.json")
    config.save_to_json(config_path)
    print(f"[✓] Configuration saved to {config_path}")
    
    print(f"\n[✓] Training finished for {config.model_type.upper()}")
    append_run_status(config.results_dir, f"TRAIN_DONE {config.model_type.upper()}")


if __name__ == "__main__":
    main()
