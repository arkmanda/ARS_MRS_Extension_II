"""
ARS Reward Objective

Implements altruism-based reward computation for the original ARS model.
Preserves exact behavior from original environment implementation.

Formula (from original environment):
    reward = alpha * distance_saved - (1 - alpha) * detour_cost + altruism_gain
"""

import numpy as np
from typing import Dict, Any
from objectives.reward_interface import RewardObjective
from config import ARSCoefficients


class ARSObjective(RewardObjective):
    """Altruistic Ride-Sharing MADDPG Objective
    
    Original ARS model where agents are motivated by:
    1. Distance savings (distance_benefit term)
    2. Detour penalty (efficiency cost term)
    3. Altruism gain (social welfare term)
    
    All three compete in the reward signal, creating emergent participation patterns.
    """
    
    def __init__(self, env, coefficients: ARSCoefficients):
        """
        Initialize ARS objective.
        
        Args:
            env: Environment reference
            coefficients: ARSCoefficients with alpha and detour_penalty
        """
        self.env = env
        self.coefficients = coefficients
        self.alpha = coefficients.alpha
        self.detour_penalty = coefficients.detour_penalty
    
    def compute_reward(self, driver, rider, driver_idx, rider_idx, env, 
                      driver_altruism_increase: float = 0.0, **kwargs) -> float:
        """
        Compute ARS reward for driver picking up rider.
        
        Formula:
            R = α * distance_saved - (1-α) * detour_cost + Δ_altruism
        
        Args:
            driver: Driver agent object
            rider: Rider agent object
            driver_idx: Driver index in environment
            rider_idx: Rider index in environment
            env: Environment reference
            driver_altruism_increase: Altruism points gained by driver from rider
            **kwargs: Additional unused arguments
            
        Returns:
            Tanh-normalized reward value
        """
        # Distance savings (positive reward)
        distance_saved = driver._calculate_positive_reward(rider)
        
        # Detour cost (negative reward when > 0)
        detour_cost = driver._calculate_detour_cost(rider)
        
        # Altruism gain from accepting this rider
        altruism_gain = driver_altruism_increase if driver_altruism_increase > 0 else 0.0
        
        # Combine: ARS reward = alpha * savings - (1-alpha) * detour + altruism_gain
        raw_reward = (
            self.alpha * distance_saved -
            (1 - self.alpha) * detour_cost +
            altruism_gain
        )
        
        # Apply hyperbolic tangent normalization (as in original environment)
        normalized_reward = np.tanh(raw_reward)
        
        return float(normalized_reward)
    
    def get_name(self) -> str:
        """Return objective name"""
        return "ARS (Altruistic Ride-Sharing)"
    
    def get_coefficients(self) -> Dict[str, Any]:
        """Return current coefficient values"""
        return {
            'alpha': self.alpha,
            'detour_penalty': self.detour_penalty,
            'model': 'ars',
        }
    
    def update_trajectory_metrics(self, **kwargs) -> None:
        """
        ARS has no temporal wealth accumulation, so this is a no-op.
        Altruism is tracked in environment but not used for future decisions.
        """
        pass
    
    @staticmethod
    def validate_reward(reward: float) -> bool:
        """Validate that reward is properly computed"""
        return isinstance(reward, (float, np.floating)) and -1.0 <= reward <= 1.0
    
    def __repr__(self):
        return (f"ARSObjective(alpha={self.alpha}, "
                f"detour_penalty={self.detour_penalty})")


class ARSRewardLogger:
    """Helper class to log ARS reward computation for debugging"""
    
    def __init__(self):
        self.logs = []
    
    def log_reward(self, driver_idx: int, rider_idx: int, 
                  distance_saved: float, detour_cost: float, 
                  altruism_gain: float, final_reward: float):
        """Log reward components for analysis"""
        self.logs.append({
            'driver': driver_idx,
            'rider': rider_idx,
            'distance_saved': distance_saved,
            'detour_cost': detour_cost,
            'altruism_gain': altruism_gain,
            'final_reward': final_reward,
        })
    
    def clear(self):
        """Clear logs"""
        self.logs = []
    
    def get_summary(self) -> Dict[str, float]:
        """Get aggregate statistics"""
        if not self.logs:
            return {}
        
        distances = [log['distance_saved'] for log in self.logs]
        detours = [log['detour_cost'] for log in self.logs]
        altruisms = [log['altruism_gain'] for log in self.logs]
        rewards = [log['final_reward'] for log in self.logs]
        
        return {
            'avg_distance_saved': float(np.mean(distances)),
            'avg_detour_cost': float(np.mean(detours)),
            'avg_altruism_gain': float(np.mean(altruisms)),
            'avg_final_reward': float(np.mean(rewards)),
            'num_rewards_computed': len(self.logs),
        }
