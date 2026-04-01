"""
Reward Objective Interface

Abstract base class defining the interface for reward computation.
Both ARS and MRS objectives implement this interface.
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Any


class RewardObjective(ABC):
    """Abstract base class for reward objectives"""
    
    @abstractmethod
    def compute_reward(self, driver, rider, driver_idx, rider_idx, env, **kwargs) -> float:
        """
        Compute reward for a driver picking up a rider.
        
        Args:
            driver: Driver agent object
            rider: Rider agent object
            driver_idx: Driver index in environment
            rider_idx: Rider index in environment
            env: Environment reference
            **kwargs: Additional arguments (objective-specific)
            
        Returns:
            Computed reward value (float)
        """
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Return name of this objective"""
        pass
    
    @abstractmethod
    def get_coefficients(self) -> Dict[str, Any]:
        """Return current coefficient values as dictionary"""
        pass
    
    @abstractmethod
    def update_trajectory_metrics(self, **kwargs) -> None:
        """Update any temporal metrics (e.g., wealth accumulation)"""
        pass


class ObjectiveFactory:
    """Factory for creating reward objectives"""
    
    _objectives = {}
    
    @classmethod
    def register(cls, name: str, objective_class):
        """Register an objective class"""
        cls._objectives[name] = objective_class
    
    @classmethod
    def create(cls, model_type: str, env, config):
        """Create objective instance based on model type"""
        if model_type == "ars":
            from objectives.ars_reward import ARSObjective
            return ARSObjective(env, config.ars_coeffs)
        elif model_type == "mrs":
            from objectives.mrs_reward import MRSObjective
            return MRSObjective(env, config.mrs_coeffs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    @classmethod
    def get_objective_names(cls):
        """Return list of available objectives"""
        return list(cls._objectives.keys())
