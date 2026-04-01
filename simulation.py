#!/usr/bin/env python3
"""
Post-Training Simulation Pipeline

Runs trained ARS and MRS models through evaluation episodes and computes
all metrics for comparison: mobility, efficiency, fairness, stability, social cohesion.
"""

import argparse
import os
import json
import numpy as np
import pickle
import tensorflow as tf
from typing import Dict, List, Any, Tuple
from collections import defaultdict

from env.env import Env
from models.maddpg import MADDPGAgentTrainer
from utils.prioritized_replaybuffer import CentralizedReplayBuffer
from config import ExperimentConfig
from objectives.reward_interface import ObjectiveFactory
from metrics.mobility_metrics import MobilityMetrics, EfficiencyMetrics
from social_cohesion.network_analysis import InteractionGraph, SocialCohesionAnalyzer


class SimulationRunner:
    """
    Run simulation and compute comprehensive metrics for ARS vs MRS comparison.
    """
    
    def __init__(self, model_config: ExperimentConfig, checkpoint_dir: str, enable_birth_death: bool = False):
        """
        Initialize simulation runner.
        
        Args:
            model_config: Experiment configuration
            checkpoint_dir: Directory containing trained model checkpoints
        """
        self.config = model_config
        self.checkpoint_dir = checkpoint_dir
        self.enable_birth_death = enable_birth_death
        
        # Initialize environment
        self.env = Env(
            height=model_config.dataset_config.grid_size,
            width=model_config.dataset_config.grid_size,
            numAgents=model_config.dataset_config.num_agents,
            dataset_folder=model_config.dataset_config.dataset_folder,
            initial_active_agents=model_config.dataset_config.initial_active_agents,
            altruism_distribution=model_config.dataset_config.altruism_distribution,
            total_days=model_config.num_days,
            population_mode=model_config.model_type,
        )
        
        # Create objective (reuses same config as training)
        self.objective = ObjectiveFactory.create(model_config.model_type, self.env, model_config)
        
        # Initialize metrics
        self.mobility_metrics = MobilityMetrics(
            self.env.weight_matrix,
            self.env.time_weight_matrix,
            carbon_per_km=0.192
        )
        
        # Initialize social cohesion analyzer
        self.cohesion_analyzer = SocialCohesionAnalyzer(self.env.numAgents)
        
        # Storage for results
        self.daily_results = {}

    def _calculate_path_time(self, path: List[Tuple[int, int]]) -> float:
        """Calculate total path travel time from the directional time-weight matrix."""
        total_time = 0.0
        for i in range(len(path) - 1):
            x1, y1 = path[i]
            x2, y2 = path[i + 1]

            if x2 - x1 == -1:
                dir_idx = 0
            elif x2 - x1 == 1:
                dir_idx = 1
            elif y2 - y1 == -1:
                dir_idx = 2
            elif y2 - y1 == 1:
                dir_idx = 3
            else:
                continue

            total_time += float(self.env.time_weight_matrix[x1, y1, dir_idx])
        return total_time

    @staticmethod
    def _direction_index(prev_pos: Tuple[int, int], next_pos: Tuple[int, int]) -> int:
        """Map one-step movement to directional index used in weight matrices."""
        x1, y1 = prev_pos
        x2, y2 = next_pos
        if x2 - x1 == -1:
            return 0
        if x2 - x1 == 1:
            return 1
        if y2 - y1 == -1:
            return 2
        if y2 - y1 == 1:
            return 3
        return -1

    def _compute_episode_transport_metrics(
        self,
        episode_shared_distance: Dict[str, float],
        episode_shared_time: Dict[str, float],
    ) -> Dict[str, float]:
        """Compute original-style transport metrics for one completed episode."""
        total_distance_sharing = 0.0
        total_distance_no_sharing = 0.0
        per_agent_sharing = []
        per_agent_no_sharing = []
        agent_dist_sharing = {}
        agent_dist_no_sharing = {}
        trip_time_sharing = []
        trip_time_no_sharing = []
        detour_factors = []
        vehicle_utilizations = []
        altruism_scores = []

        for idx, agent in enumerate(self.env.agents):
            role = self.env.agent_role.get(agent, "active")
            if role in ["dropout", "never_joined"]:
                continue

            agent_obj = self.env.agent_objects[idx]

            # Altruism trend
            altruism_scores.append(float(self.env.altruism_points_day.get(agent, 0.5)))

            direct_path = agent_obj._dijkstra_path(tuple(agent_obj.start_position), tuple(agent_obj.destination))
            direct_distance = float(agent_obj._calculate_path_length(direct_path))
            direct_time = float(self._calculate_path_time(direct_path))

            if role == "driver":
                shared_distance = float(episode_shared_distance.get(agent, 0.0))
                shared_time = float(episode_shared_time.get(agent, 0.0))

                riders_picked = len(self.env.riders_drivers.get(agent, []))
                vehicle_utilizations.append(float(1.0 + riders_picked))

                detour = max(0.0, shared_distance - direct_distance)
                if direct_distance > 1e-8:
                    detour_factors.append(float(detour / direct_distance))
            else:
                # Riders that were picked up contribute 0 personal sharing distance/time
                if getattr(agent_obj, "being_picked_up", False):
                    shared_distance = 0.0
                    shared_time = 0.0
                else:
                    shared_distance = direct_distance
                    shared_time = direct_time

            total_distance_sharing += shared_distance
            total_distance_no_sharing += direct_distance
            per_agent_sharing.append(shared_distance)
            per_agent_no_sharing.append(direct_distance)
            agent_dist_sharing[agent] = shared_distance
            agent_dist_no_sharing[agent] = direct_distance

            if shared_time > 0:
                trip_time_sharing.append(shared_time)
            if direct_time > 0:
                trip_time_no_sharing.append(direct_time)

        return {
            "total_distance_sharing": float(total_distance_sharing),
            "total_distance_no_sharing": float(total_distance_no_sharing),
            "avg_per_agent_distance_sharing": float(np.mean(per_agent_sharing)) if per_agent_sharing else 0.0,
            "agent_dist_sharing": agent_dist_sharing,
            "agent_dist_no_sharing": agent_dist_no_sharing,
            "avg_per_agent_distance_no_sharing": float(np.mean(per_agent_no_sharing)) if per_agent_no_sharing else 0.0,
            "avg_trip_time_sharing": float(np.mean(trip_time_sharing)) if trip_time_sharing else 0.0,
            "avg_trip_time_no_sharing": float(np.mean(trip_time_no_sharing)) if trip_time_no_sharing else 0.0,
            "avg_vehicle_utilization": float(np.mean(vehicle_utilizations)) if vehicle_utilizations else 0.0,
            "avg_altruism": float(np.mean(altruism_scores)) if altruism_scores else 0.0,
            "avg_driver_detour_factor": float(np.mean(detour_factors)) if detour_factors else 0.0,
        }
    
    def load_trainers(self, checkpoint_path: str) -> List[MADDPGAgentTrainer]:
        """
        Load trained model from checkpoint.
        
        Args:
            checkpoint_path: Path to pickle checkpoint file
            
        Returns:
            List of loaded trainers
        """
        obs_shape_n = [self.env.observation_space().shape[0] for _ in range(self.env.numAgents)]
        act_space_n = [self.env.action_space() for _ in range(self.env.numAgents)]
        
        # Create dummy trainers just to load weights
        centralized_buffer = CentralizedReplayBuffer(
            num_agents=self.env.numAgents,
            state_dim=obs_shape_n[0],
            action_dim=act_space_n[0].n,
            max_size=self.config.maddpg_config.buffer_size,
        )

        trainer_args = argparse.Namespace(
            device=self.config.device,
            gpu_id=self.config.gpu_id,
            actor_lr=self.config.maddpg_config.actor_lr_multiplier,
            actor_hidden1=self.config.maddpg_config.actor_hidden1,
            actor_hidden2=self.config.maddpg_config.actor_hidden2,
            critic_hidden1=self.config.maddpg_config.critic_hidden1,
            critic_hidden2=self.config.maddpg_config.critic_hidden2,
            batch_size=self.config.maddpg_config.batch_size,
            max_episode_len=self.config.maddpg_config.max_episode_len,
            gamma=self.config.maddpg_config.gamma,
            tau=self.config.maddpg_config.tau,
            reg_coef=self.config.maddpg_config.reg_coef,
        )
        
        trainers = []
        for i in range(self.env.numAgents):
            trainer = MADDPGAgentTrainer(
                name=f"agent_{i}",
                learning_rate=self.config.maddpg_config.learning_rate,
                obs_shape_n=obs_shape_n,
                act_space_n=act_space_n,
                centralized_buffer=centralized_buffer,
                agent_index=i,
                args=trainer_args,
                local_q_func=False
            )
            trainers.append(trainer)
        
        # Load weights from checkpoint
        with open(checkpoint_path, "rb") as f:
            weights_dict = pickle.load(f)
        
        for i, trainer in enumerate(trainers):
            trainer.actor.set_weights(weights_dict[f"agent_{i}_actor_weights"])
            trainer.critic.set_weights(weights_dict[f"agent_{i}_critic_weights"])
            trainer.actor_target.set_weights(weights_dict[f"agent_{i}_actor_target_weights"])
            trainer.critic_target.set_weights(weights_dict[f"agent_{i}_critic_target_weights"])
        
        print(f"[✓] Loaded trained model from {checkpoint_path}")
        return trainers
    
    def run_episodes(self, trainers, num_episodes: int = 10) -> Dict[str, Any]:
        """
        Run simulation episodes with trained model.
        
        Args:
            trainers: List of MADDPG trainers
            num_episodes: Number of episodes to run
            
        Returns:
            Dictionary of episode-level metrics
        """
        print(f"\n[*] Running {num_episodes} simulation episodes...")
        
        episode_metrics = defaultdict(list)
        interaction_graph = InteractionGraph(self.env.numAgents)
        social_cohesion_episode = defaultdict(list)

        grid_h = self.config.dataset_config.grid_size
        grid_w = self.config.dataset_config.grid_size
        traffic_sharing_accum = np.zeros((grid_h, grid_w), dtype=np.float64)
        traffic_no_sharing_accum = np.zeros((grid_h, grid_w), dtype=np.float64)
        
        for episode in range(num_episodes):
            # Keep reset sequence consistent with training path.
            self.env.reset_day(episode + 1, enable_birth_death=self.enable_birth_death)
            state, info = self.env.reset(enable_dropout=False, enable_birth_death=self.enable_birth_death)
            done = False
            step = 0
            episode_reward = np.zeros(self.env.numAgents)
            episode_shared_distance = {agent: 0.0 for agent in self.env.agents}
            episode_shared_time = {agent: 0.0 for agent in self.env.agents}
            episode_paths = {
                agent: [tuple(self.env.agent_objects[i].position)]
                for i, agent in enumerate(self.env.agents)
            }
            ride_offers = 0
            ride_accepts = 0
            episode_graph = InteractionGraph(self.env.numAgents)
            
            while not done and step < self.config.maddpg_config.max_episode_len:
                # Generate action masks
                action_masks = np.zeros((self.env.numAgents, self.env.numAgents + 1))
                for i in range(self.env.numAgents):
                    if info[i] == 1:
                        action_masks[i][self.env.numAgents] = 1.0  # No-op
                        nearby_grid = np.array(state[i][3:])
                        nearby_rider_ids = nearby_grid[nearby_grid != -1]
                        action_masks[i][nearby_rider_ids] = 1.0
                
                # Get actions (greedy, no exploration)
                actions = []
                for i, trainer in enumerate(trainers):
                    agent_name = self.env.agents[i]
                    is_driver = self.env.agent_role.get(agent_name, "") == "driver"
                    if is_driver:
                        valid_rider_actions = np.where(action_masks[i][:self.env.numAgents] > 0)[0]
                        ride_offers += int(len(valid_rider_actions))

                    logits = trainer.actor(np.array([state[i]], dtype=np.float32)).numpy()[0]
                    masked_logits = logits.copy()
                    masked_logits[action_masks[i] == 0] = -1e9
                    action = np.argmax(masked_logits)
                    actions.append(action)

                    if is_driver and action < self.env.numAgents:
                        ride_accepts += 1
                
                prev_positions = {
                    agent: tuple(self.env.agent_objects[i].position)
                    for i, agent in enumerate(self.env.agents)
                }

                # Step environment
                next_state, rewards, done, info = self.env.step(np.array(actions))
                episode_reward += rewards

                # Accumulate per-agent movement distance/time for this step
                for i, agent in enumerate(self.env.agents):
                    if self.env.agent_role.get(agent, "active") in ["dropout", "never_joined"]:
                        continue

                    curr_pos = tuple(self.env.agent_objects[i].position)
                    prev_pos = prev_positions[agent]
                    dir_idx = self._direction_index(prev_pos, curr_pos)
                    if dir_idx >= 0:
                        x, y = prev_pos
                        episode_shared_distance[agent] += float(self.env.weight_matrix[x, y, dir_idx])
                        episode_shared_time[agent] += float(self.env.time_weight_matrix[x, y, dir_idx])
                        episode_paths[agent].append(curr_pos)
                
                # Record interactions for social cohesion
                for i, agent in enumerate(self.env.agents):
                    if actions[i] < self.env.numAgents:  # Valid pickup action
                        rider_agent = self.env.agents[actions[i]]
                        interaction_graph.add_interaction(
                            i,
                            actions[i],
                            altruism_score=self.env.altruism_points_day.get(rider_agent, 0.5),
                            driver_altruism=self.env.altruism_points_day.get(agent, 0.5),
                            rider_altruism=self.env.altruism_points_day.get(rider_agent, 0.5),
                            driver_wealth=self.env.mrs_wealth.get(agent, None),
                            rider_wealth=self.env.mrs_wealth.get(rider_agent, None),
                        )
                        episode_graph.add_interaction(i, actions[i],
                                                      altruism_score=self.env.altruism_points_day.get(rider_agent, 0.5),
                                                      driver_altruism=self.env.altruism_points_day.get(agent, 0.5),
                                                      rider_altruism=self.env.altruism_points_day.get(rider_agent, 0.5),
                                                      driver_wealth=self.env.mrs_wealth.get(agent, None),
                                                      rider_wealth=self.env.mrs_wealth.get(rider_agent, None))
                
                state = next_state
                step += 1

            transport = self._compute_episode_transport_metrics(
                episode_shared_distance,
                episode_shared_time,
            )

            # Build no-sharing and sharing traffic density maps for this episode.
            traffic_sharing_ep = np.zeros((grid_h, grid_w), dtype=np.float64)
            traffic_no_sharing_ep = np.zeros((grid_h, grid_w), dtype=np.float64)
            for i, agent in enumerate(self.env.agents):
                role = self.env.agent_role.get(agent, "active")
                if role in ["dropout", "never_joined"]:
                    continue

                for x, y in episode_paths.get(agent, []):
                    if 0 <= x < grid_h and 0 <= y < grid_w:
                        traffic_sharing_ep[x, y] += 1

                agent_obj = self.env.agent_objects[i]
                direct_path = agent_obj._dijkstra_path(tuple(agent_obj.start_position), tuple(agent_obj.destination))
                for x, y in direct_path:
                    if 0 <= x < grid_h and 0 <= y < grid_w:
                        traffic_no_sharing_ep[x, y] += 1

            traffic_sharing_accum += traffic_sharing_ep
            traffic_no_sharing_accum += traffic_no_sharing_ep

            denom = float(np.sum(traffic_no_sharing_ep))
            reduction_pct = ((np.sum(traffic_no_sharing_ep) - np.sum(traffic_sharing_ep)) / denom * 100.0) if denom > 0 else 0.0

            cohesion_ep = episode_graph.compute_all_metrics()
            social_cohesion_episode['reciprocity'].append(float(cohesion_ep['reciprocity']['reciprocity']))
            social_cohesion_episode['avg_degree_of_separation'].append(
                float(cohesion_ep['degree_of_separation']['avg_degree_of_separation'])
            )
            social_cohesion_episode['clustering'].append(float(cohesion_ep['clustering']['avg_clustering_coefficient']))
            social_cohesion_episode['giant_component_ratio'].append(
                float(cohesion_ep['components']['giant_component_ratio'])
            )
            social_cohesion_episode['global_efficiency'].append(
                float(cohesion_ep['density_efficiency']['global_efficiency'])
            )
            social_cohesion_episode['directed_density'].append(
                float(cohesion_ep['density_efficiency']['directed_density'])
            )
            social_cohesion_episode['degree_centralization'].append(
                float(cohesion_ep['centralization']['degree_centralization'])
            )
            social_cohesion_episode['betweenness_centralization'].append(
                float(cohesion_ep['centralization']['betweenness_centralization'])
            )
            social_cohesion_episode['wealth_assortativity'].append(
                float(cohesion_ep['assortativity'].get('wealth_assortativity_coefficient', 0.0))
            )
            
            episode_metrics['rewards'].append(float(np.mean(episode_reward)))
            episode_metrics['episode'].append(episode)
            episode_metrics['total_distance_sharing'].append(transport['total_distance_sharing'])
            episode_metrics['total_distance_no_sharing'].append(transport['total_distance_no_sharing'])
            episode_metrics['avg_per_agent_distance_sharing'].append(transport['avg_per_agent_distance_sharing'])
            episode_metrics['avg_per_agent_distance_no_sharing'].append(transport['avg_per_agent_distance_no_sharing'])
            episode_metrics['avg_trip_time_sharing'].append(transport['avg_trip_time_sharing'])
            episode_metrics['avg_trip_time_no_sharing'].append(transport['avg_trip_time_no_sharing'])
            episode_metrics['avg_vehicle_utilization'].append(transport['avg_vehicle_utilization'])
            episode_metrics['avg_altruism'].append(transport['avg_altruism'])
            episode_metrics['avg_driver_detour_factor'].append(transport['avg_driver_detour_factor'])
            episode_metrics['rider_acceptance_rate_percent'].append(float((ride_accepts / ride_offers) * 100.0) if ride_offers > 0 else 0.0)
            episode_metrics['traffic_reduction_percent'].append(float(reduction_pct))
            
            if (episode + 1) % 5 == 0:
                print(f"  Episode {episode+1}/{num_episodes}: avg_reward={np.mean(episode_reward):.3f}")
        
        # Add social cohesion metrics
        self.cohesion_analyzer.add_day_graph(0, interaction_graph)
        
        total_no_sharing = float(np.sum(traffic_no_sharing_accum))
        overall_reduction = ((np.sum(traffic_no_sharing_accum) - np.sum(traffic_sharing_accum)) / total_no_sharing * 100.0) if total_no_sharing > 0 else 0.0

        graph_nodes = [{
            'id': int(n),
            'in_degree': int(interaction_graph.graph.in_degree(n)),
            'out_degree': int(interaction_graph.graph.out_degree(n)),
            'altruism': float(interaction_graph.agent_altruism.get(n, 0.5)),
            'wealth': float(interaction_graph.agent_wealth.get(n, 0.0)),
        } for n in interaction_graph.graph.nodes()]
        graph_edges = [{
            'source': int(u),
            'target': int(v),
            'weight': float(d.get('weight', 1.0)),
            'altruism_avg': float(d.get('altruism_avg', 0.5)),
        } for u, v, d in interaction_graph.graph.edges(data=True)]

        return {
            'env_tracking': {
                'agent_dropout_events': self.env.agent_dropout_events,
                'reintegration_events': self.env.reintegration_events,
                'agent_return_events': self.env.agent_return_events,
                'daily_dropouts': getattr(self.env, 'daily_dropouts', {}),
                'daily_births': getattr(self.env, 'daily_births', {}),
            },
            'episode_metrics': dict(episode_metrics),
            'social_cohesion': interaction_graph.compute_all_metrics(),
            'social_cohesion_episode': dict(social_cohesion_episode),
            'traffic_density': {
                'with_sharing': traffic_sharing_accum.tolist(),
                'no_sharing': traffic_no_sharing_accum.tolist(),
                'reduction': (traffic_no_sharing_accum - traffic_sharing_accum).tolist(),
                'overall_reduction_percent': float(overall_reduction),
            },
            'interaction_graph': {
                'nodes': graph_nodes,
                'edges': graph_edges,
            },
        }
    
    def export_results(self, all_results: Dict[str, Any], output_dir: str):
        """
        Export all simulation results to JSON.
        
        Args:
            all_results: Complete results dictionary
            output_dir: Output directory
        """
        os.makedirs(output_dir, exist_ok=True)
        
        output_file = os.path.join(output_dir, f"simulation_results_{self.config.model_type}.json")
        
        # Convert numpy types for JSON serialization
        results_json = json.dumps(all_results, indent=2, default=str)
        
        with open(output_file, "w") as f:
            f.write(results_json)
        
        print(f"[✓] Results exported to {output_file}")


def parse_sim_args():
    """Parse simulation arguments"""
    parser = argparse.ArgumentParser("ARS vs MRS Simulation")
    
    parser.add_argument("--model", type=str, choices=["ars", "mrs"], required=True)
    parser.add_argument("--config", type=str, required=True,
                       help="Path to experiment config JSON")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to trained model checkpoint")
    parser.add_argument("--episodes", type=int, default=10,
                       help="Number of simulation episodes")
    parser.add_argument("--days", type=int, default=None,
                       help="Number of simulation days (alias for episodes and env horizon override)")
    parser.add_argument("--enable-birth-death", action="store_true", default=False,
                       help="Enable dynamic birth-death population process during simulation")
    parser.add_argument("--initial-active-agents", type=int, default=None,
                       help="Initial active agents when birth-death is enabled")
    parser.add_argument("--device", type=str, choices=["gpu", "cpu"], default="cpu",
                       help="Device for simulation inference (default: cpu)")
    parser.add_argument("--gpu-id", type=str, default="0",
                       help="GPU id if --device gpu")
    parser.add_argument("--output-dir", type=str, default="results")
    
    return parser.parse_args()


def configure_sim_device(device: str, gpu_id: str):
    """Configure TF device for simulation inference."""
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass
        print("Simulation device: CPU")
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
        print(f"Simulation device: GPU ({gpu_id})")
    else:
        print("No GPU available for simulation, using CPU fallback")


def main():
    """Main simulation entry point"""
    args = parse_sim_args()
    
    print(f"\n{'='*60}")
    print(f"ARS vs MRS Simulation")
    print(f"{'='*60}")
    print(f"Model: {args.model.upper()}")
    print(f"Config: {args.config}")
    print(f"Checkpoint: {args.checkpoint}")

    configure_sim_device(args.device, args.gpu_id)
    
    # Load configuration
    config = ExperimentConfig.load_from_json(args.config)
    config.device = args.device
    
    if args.initial_active_agents is not None:
        config.dataset_config.initial_active_agents = args.initial_active_agents

    # Support ARS-original style invocation where simulation horizon is provided as --days.
    if args.days is not None:
        config.num_days = args.days
        sim_episodes = args.days
    else:
        sim_episodes = args.episodes
    
    # Create simulation runner
    runner = SimulationRunner(config, args.checkpoint, enable_birth_death=args.enable_birth_death)
    
    # Load trained model
    if not os.path.exists(args.checkpoint):
        print(f"[!] Checkpoint not found: {args.checkpoint}")
        return
    
    trainers = runner.load_trainers(args.checkpoint)
    
    # Run simulation
    results = runner.run_episodes(trainers, num_episodes=sim_episodes)
    
    # Add metadata
    results['config'] = config.to_dict()
    results['model_type'] = args.model
    
    # Export results
    runner.export_results(results, args.output_dir)
    
    print(f"\n[✓] Simulation complete!")
    print(f"Social Cohesion Metrics:")
    cohesion = results['social_cohesion']
    print(f"  Reciprocity: {cohesion['reciprocity']['reciprocity']:.3f}")
    print(f"  Avg Degree of Separation: {cohesion['degree_of_separation']['avg_degree_of_separation']:.2f}")
    print(f"  Clustering Coefficient: {cohesion['clustering']['avg_clustering_coefficient']:.3f}")


if __name__ == "__main__":
    main()
