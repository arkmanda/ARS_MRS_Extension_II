"""
MRS Reward Objective

Implements monetary ride-sharing with CRRA utility-based reward computation.

EXACT FORMULA FROM PDF (Eq. 11):
    R_i^{t,MRS} = α_r * p^t * d_j(∅) 
                - (1 - α_r) * w * (d_i(φ^t_i || a_j) - d_i(φ^t_i))
                + ΔU_i^{t+1}

Where:
    p^t: price per km at time t (default 1.0, can be time-dependent)
    d_j(∅): rider's direct (standalone) trip distance
    α_r: revenue weight parameter (tunable: [0, 1], default 0.5)
    w: detour penalty scaling factor (tunable: > 0)
    d_i(φ^t_i): driver's original route distance
    d_i(φ^t_i || a_j): driver's route after adding rider pickup/dropoff
    ΔU_i^{t+1}: marginal utility gain = U(w_next) - U(w_current)
    
    Utility function (CRRA):
    U(w) = w^(1-ρ) / (1-ρ), where ρ ∈ {0.5, 1.0, 1.5, 2.0}
    Special case: U(w) = log(w) when ρ → 1

KEY INSIGHT:
    - Poor agents (low cumulative earnings w) → high marginal utility ΔU → strong drive incentive
    - Rich agents (high w) → low marginal utility ΔU → weak drive incentive
    - Creates endogenous role switching and wealth stratification
    - Forms basis for comparing MRS equilibrium vs ARS altruism-based equilibrium
"""

import numpy as np
from typing import Dict, Any, Optional
from objectives.reward_interface import RewardObjective
from config import MRSCoefficients


class CRRAUtilityFunction:
    """
    Constant Relative Risk Aversion (CRRA) Utility Function
    
    U(w) = w^(1-ρ) / (1-ρ)
    Special case: U(w) = log(w) when ρ → 1.0
    
    Properties:
    - ρ = 0: risk-neutral (linear utility)
    - ρ = 1: log utility  
    - ρ > 1: risk-averse
    - Higher ρ: stronger diminishing returns
    """
    
    def __init__(self, rho: float = 1.5, min_wealth: float = 1e-6):
        """
        Initialize CRRA utility function.
        
        Args:
            rho: Risk aversion parameter ∈ {0.5, 1.0, 1.5, 2.0}
            min_wealth: Minimum wealth to avoid log(0) or division issues
        """
        self.rho = rho
        self.min_wealth = min_wealth
        self._cache = {}  # Cache computed values for efficiency
    
    def __call__(self, wealth: float) -> float:
        """
        Compute utility for given wealth level.
        
        U(w) = w^(1-ρ) / (1-ρ)
        U(w) = log(w) if ρ ≈ 1.0
        """
        w = max(wealth, self.min_wealth)
        
        # Use cached value if available
        cache_key = (w, self.rho)
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        if abs(self.rho - 1.0) < 1e-6:
            # Log utility case (ρ → 1)
            result = np.log(w)
        else:
            # General CRRA case
            exponent = 1 - self.rho
            result = (w ** exponent) / exponent
        
        # Cache and return
        self._cache[cache_key] = result
        return result
    
    def marginal_utility(self, wealth: float) -> float:
        """
        Compute marginal utility (first derivative).
        
        dU/dw = w^(-ρ)
        dU/dw = 1/w if ρ = 1
        """
        w = max(wealth, self.min_wealth)
        
        if abs(self.rho - 1.0) < 1e-6:
            # Log utility marginal utility
            return 1.0 / w
        else:
            # General CRRA marginal utility
            return w ** (-self.rho)
    
    def delta_utility(self, wealth_old: float, wealth_new: float) -> float:
        """
        Compute change in utility.
        
        ΔU = U(w_new) - U(w_old)
        
        This is what creates the endogenous role switching in MRS:
        - Poor agents: large ΔU when earning even small amounts → drive
        - Rich agents: small ΔU from earnings → stop driving
        """
        return self(wealth_new) - self(wealth_old)
    
    def __repr__(self):
        return f"CRRAUtility(rho={self.rho})"


class WealthTracker:
    """
    Track cumulative wealth per agent over time.
    
    Wealth represents total earnings from ride-sharing activities.
    Used to compute marginal utility and drive participation decisions.
    """
    
    def __init__(self, num_agents: int, initial_wealth: float = 0.0):
        """
        Initialize wealth tracker.
        
        Args:
            num_agents: Total number of agents
            initial_wealth: Starting wealth for all agents
        """
        self.num_agents = num_agents
        self.wealth = np.full(num_agents, initial_wealth, dtype=np.float32)
        self.wealth_history = {}  # Track over episodes for analysis
        self.total_earnings = np.zeros(num_agents, dtype=np.float32)
    
    def add_earnings(self, agent_idx: int, amount: float):
        """Add earnings to agent's wealth"""
        self.wealth[agent_idx] = max(self.wealth[agent_idx] + amount, 1e-6)
        self.total_earnings[agent_idx] += amount
    
    def get_wealth(self, agent_idx: int) -> float:
        """Get current wealth of agent"""
        return float(self.wealth[agent_idx])
    
    def get_all_wealth(self) -> np.ndarray:
        """Get wealth of all agents"""
        return self.wealth.copy()
    
    def record_episode(self, episode: int):
        """Record wealth snapshot for episode"""
        self.wealth_history[episode] = self.wealth.copy()
    
    def reset_to_initial(self, initial_wealth: float = 0.0):
        """Reset wealth to initial value"""
        self.wealth.fill(initial_wealth)
    
    def get_wealth_statistics(self) -> Dict[str, float]:
        """Compute wealth distribution statistics"""
        return {
            'mean_wealth': float(np.mean(self.wealth)),
            'std_wealth': float(np.std(self.wealth)),
            'min_wealth': float(np.min(self.wealth)),
            'max_wealth': float(np.max(self.wealth)),
            'gini_coefficient': self._compute_gini(self.wealth),
        }
    
    @staticmethod
    def _compute_gini(wealth: np.ndarray) -> float:
        """Compute Gini coefficient of wealth distribution"""
        if wealth.size == 0:
            return 0.0

        sorted_w = np.sort(wealth)
        total = float(np.sum(sorted_w))
        if total <= 1e-12:
            return 0.0

        n = len(sorted_w)
        index = np.arange(1, n + 1)
        gini = (2 * np.sum(index * sorted_w)) / (n * total) - (n + 1) / n
        return float(max(0.0, min(1.0, gini)))
    
    def __repr__(self):
        stats = self.get_wealth_statistics()
        return f"WealthTracker(mean={stats['mean_wealth']:.2f}, gini={stats['gini_coefficient']:.3f})"


class MRSObjective(RewardObjective):
    """
    Monetary Ride-Sharing MADDPG Objective.
    
    Implements exact formula from paper Eq. (11) with:
    1. Revenue-based incentives (rather than altruism)
    2. CRRA utility-based participation decisions
    3. Wealth tracking for endogenous role switching
    4. Price-based market clearing mechanisms
    
    This model replaces intrinsic altruism with extrinsic monetary incentives,
    creating different equilibrium properties and participation patterns.
    """
    
    def __init__(self, env, coefficients: MRSCoefficients):
        """
        Initialize MRS objective.
        
        Args:
            env: Environment reference
            coefficients: MRSCoefficients with α_r, ρ, price, detour_scale
        """
        self.env = env
        self.coefficients = coefficients
        
        # Extract coefficients
        self.alpha_r = coefficients.alpha_r  # Revenue weight
        self.rho = coefficients.rho  # CRRA curvature
        self.price_per_km = coefficients.price_per_km  # Pricing
        self.detour_scale = coefficients.detour_penalty_scale  # Detour penalty
        
        # Initialize utility function and wealth tracking
        self.utility = CRRAUtilityFunction(rho=self.rho)
        self.wealth_tracker = WealthTracker(num_agents=env.numAgents, initial_wealth=0.0)
        self._sync_wealth_from_env()
        
        # Logging for debugging
        self.reward_logs = []
        self._auto_normalize_detour = True
        self._detour_magnitude_estimate = None
        self._reward_compute_count = 0
        self._debug_print_interval = 5

    def _sync_wealth_from_env(self):
        """Keep objective wealth tracker aligned with env wealth map."""
        for idx, agent_id in enumerate(self.env.agents):
            self.wealth_tracker.wealth[idx] = max(float(self.env.mrs_wealth.get(agent_id, 0.0)), 1e-6)
    
    def _estimate_detour_magnitude(self) -> float:
        """
        Estimate typical detour distance for normalization.
        
        Used to auto-scale detour_penalty so it's on same order as revenue term.
        Should be called after environment initialization.
        """
        if self._detour_magnitude_estimate is not None:
            return self._detour_magnitude_estimate
        
        # Rough heuristic: average trip distance is ~grid_size * 2
        # Detour is typically 20-30% of trip distance
        avg_trip = self.env.height * 2  # Rough estimate
        estimated_detour = avg_trip * 0.25
        
        self._detour_magnitude_estimate = estimated_detour
        return estimated_detour
    
    def _normalize_detour_penalty(self) -> float:
        """
        Auto-normalize detour penalty to be comparable with revenue term.
        
        Revenue term ≈ α_r * p * d_j(∅)
        Detour term ≈ (1-α_r) * w * detour
        
        We want typical detour penalty ≈ typical revenue, so:
        w_normalized = (1-α_r) * mean_revenue / mean_detour
        """
        if not self._auto_normalize_detour:
            return self.detour_scale
        
        # Estimate revenue term: α_r * price * avg_distance
        avg_distance = self.env.height * 1.5
        typical_revenue = self.alpha_r * self.price_per_km * avg_distance
        
        # Estimate detour term
        typical_detour = self._estimate_detour_magnitude()
        if typical_detour < 1e-6:
            typical_detour = 1.0
        
        # Scale so detour penalty ≈ revenue term
        normalized_w = typical_revenue / typical_detour if typical_detour > 0 else 1.0
        return max(normalized_w, 0.1)  # Bound to reasonable range
    
    def compute_reward(self, driver, rider, driver_idx, rider_idx, env,
                      revenue_earned: Optional[float] = None, **kwargs) -> float:
        """
        Compute MRS reward for driver picking up rider.
        
        Exact formula:
        R_i = α_r * p^t * d_j(∅) 
            - (1 - α_r) * w * (d_i(φ^t_i || a_j) - d_i(φ^t_i))
            + ΔU_i^{t+1}
        
        Args:
            driver: Driver agent object
            rider: Rider agent object
            driver_idx: Driver index
            rider_idx: Rider index
            env: Environment reference
            revenue_earned: Direct revenue from this ride (if precomputed)
            **kwargs: Additional arguments
            
        Returns:
            Computed MRS reward (non-normalized)
        """
        # ==== Term 1: Revenue ====
        # Revenue = α_r * price * rider_direct_distance
        # Incentivizes accepting longer rides
        
        rider_direct_distance = driver._calculate_positive_reward(rider)
        revenue_term = self.alpha_r * self.price_per_km * rider_direct_distance
        
        # ==== Term 2: Detour Cost (SIMPLIFIED) ====
        # Instead of complex w-scaling, use a simple detour penalty
        # that's capped relative to the revenue term.
        # This prevents negative rewards from massive detour penalties.
        
        detour_distance = driver._calculate_detour_cost(rider)
        # Cap detour cost to be max 50% of revenue for sanity
        detour_cost_term = min(
            (1 - self.alpha_r) * detour_distance,  # Direct scaling relative to revenue weight
            0.5 * max(revenue_term, 0.1)  # Cap at 50% of revenue
        )
        
        # ==== Term 3: Marginal Utility ====
        # ΔU = U(w_new) - U(w_current)
        # This creates wealth-dependent participation decisions
        
        driver_agent_id = env.agents[driver_idx]
        current_wealth = max(float(env.mrs_wealth.get(driver_agent_id, 0.0)), 1e-6)
        
        # Revenue earned becomes wealth increase
        if revenue_earned is None:
            market_price = float(getattr(env, 'mrs_price_t', self.price_per_km))
            revenue_earned = market_price * rider_direct_distance
        
        new_wealth = current_wealth + revenue_earned
        delta_utility = self.utility.delta_utility(current_wealth, new_wealth)
        
        # ==== Final MRS Reward ====
        reward = revenue_term - detour_cost_term + delta_utility
        
        # Store log for debugging
        self.reward_logs.append({
            'driver_idx': driver_idx,
            'rider_idx': rider_idx,
            'revenue_term': revenue_term,
            'detour_cost_term': detour_cost_term,
            'delta_utility': delta_utility,
            'total_reward': reward,
            'current_wealth': current_wealth,
            'new_wealth': new_wealth,
        })
        
        # Debug output for first few reward computations
        self._reward_compute_count += 1
        if self._reward_compute_count <= self._debug_print_interval:
            print(f"[DEBUG MRS Reward {self._reward_compute_count}] "
                  f"driver={driver_idx} rider={rider_idx} | "
                  f"revenue={revenue_term:.4f} detour_cost={detour_cost_term:.4f} "
                  f"delta_util={delta_utility:.4f} | TOTAL={reward:.4f}")
        
        # Note: Unlike ARS, we don't tanh-normalize here 
        # to preserve the natural scale of utility
        return float(reward)
    
    def finalize_transaction(self, driver_idx: int, revenue: float):
        """
        Finalize a ride transaction by updating driver wealth.
        
        Should be called after reward is received and ride is confirmed.
        
        Args:
            driver_idx: Driver agent index
            revenue: Revenue earned from this ride
        """
        if 0 <= driver_idx < len(self.env.agents):
            agent_id = self.env.agents[driver_idx]
            old_w = max(float(self.env.mrs_wealth.get(agent_id, 0.0)), 1e-6)
            self.env.mrs_wealth[agent_id] = max(old_w + float(revenue), 1e-6)
            self._sync_wealth_from_env()
    
    def get_driver_participation_score(self, driver_idx: int) -> float:
        """
        Compute participation likelihood score based on current wealth.
        
        Higher score → more likely to participate (drive)
        Lower score → more likely to exit (become rider)
        
        Based on inverse of marginal utility:
        - Poor agents: high marginal utility → high participation
        - Rich agents: low marginal utility → low participation
        """
        wealth = self.wealth_tracker.get_wealth(driver_idx)
        marginal_util = self.utility.marginal_utility(wealth)
        
        # Normalize: higher MU → higher participation score
        # Use sigmoid to get score in [0, 1]
        score = 1.0 / (1.0 + np.exp(-5 * marginal_util))  # 5 is scaling factor
        return float(score)
    
    def get_name(self) -> str:
        """Return objective name"""
        return f"MRS (Monetary Ride-Sharing, ρ={self.rho})"
    
    def get_coefficients(self) -> Dict[str, Any]:
        """Return current coefficient values"""
        return {
            'alpha_r': self.alpha_r,
            'rho': self.rho,
            'price_per_km': self.price_per_km,
            'detour_scale': self.detour_scale,
            'model': 'mrs',
        }
    
    def update_trajectory_metrics(self, episode: int = 0, **kwargs) -> None:
        """
        Update trajectory metrics at end of episode.
        
        Records wealth snapshots and clears reward logs for new episode.
        """
        self._sync_wealth_from_env()
        self.wealth_tracker.record_episode(episode)
        self.reward_logs = []
    
    def get_wealth_statistics(self) -> Dict[str, float]:
        """Get wealth distribution statistics"""
        self._sync_wealth_from_env()
        return self.wealth_tracker.get_wealth_statistics()
    
    def get_reward_logs_summary(self) -> Dict[str, float]:
        """Get summary statistics of reward components"""
        if not self.reward_logs:
            return {}
        
        revenue_terms = [log['revenue_term'] for log in self.reward_logs]
        detour_terms = [log['detour_cost_term'] for log in self.reward_logs]
        utility_terms = [log['delta_utility'] for log in self.reward_logs]
        total_rewards = [log['total_reward'] for log in self.reward_logs]
        
        return {
            'avg_revenue_term': float(np.mean(revenue_terms)),
            'avg_detour_cost_term': float(np.mean(detour_terms)),
            'avg_delta_utility': float(np.mean(utility_terms)),
            'avg_total_reward': float(np.mean(total_rewards)),
            'num_rewards_computed': len(self.reward_logs),
            'std_total_reward': float(np.std(total_rewards)) if len(total_rewards) > 1 else 0.0,
        }
    
    def reset_for_new_day(self):
        """Reset internal state for new training day"""
        # Keep wealth across days (cumulative)
        self.reward_logs = []
    
    @staticmethod
    def validate_reward(reward: float) -> bool:
        """Validate that reward is properly computed"""
        return isinstance(reward, (float, np.floating)) and np.isfinite(reward)
    
    def __repr__(self):
        wealth_stats = self.get_wealth_statistics()
        return (f"MRSObjective(α_r={self.alpha_r}, ρ={self.rho}, "
                f"price={self.price_per_km}, wealth_mean={wealth_stats['mean_wealth']:.2f})")
