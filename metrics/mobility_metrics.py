"""
Metrics Module - Mobility and Efficiency Metrics

Computes core mobility metrics: distance, trip time, carbon emissions, 
vehicle utilization, and rider acceptance rates.
"""

import numpy as np
from typing import Dict, List, Tuple, Any
from collections import defaultdict


class MobilityMetrics:
    """Compute mobility-related metrics"""
    
    def __init__(self, weight_matrix, time_weight_matrix, carbon_per_km: float = 0.192):
        """
        Initialize mobility metrics calculator.
        
        Args:
            weight_matrix: Distance weight matrix
            time_weight_matrix: Time weight matrix
            carbon_per_km: kg CO2 per kilometer (default: 0.192 from original)
        """
        self.weight_matrix = weight_matrix
        self.time_weight_matrix = time_weight_matrix
        self.carbon_per_km = carbon_per_km
        
        # Storage for metrics
        self.daily_metrics = defaultdict(dict)
    
    def compute_distance_metrics(self, agents_objects, driver_paths, rider_paths) -> Dict[str, Any]:
        """
        Compute distance-based metrics.
        
        Returns:
            Dict with total_distance_sharing, total_distance_no_sharing, detour_factor, etc.
        """
        if not driver_paths:
            return {}
        
        total_driver_dist = sum(len(path) for path in driver_paths)
        total_rider_direct_dist = sum(len(path) for path in rider_paths)
        
        metrics = {
            'total_driver_distance': float(total_driver_dist),
            'total_rider_direct_distance': float(total_rider_direct_dist),
        }
        
        # Detour factor calculation
        if total_rider_direct_dist > 0:
            detour_factor = (total_driver_dist - total_rider_direct_dist) / total_rider_direct_dist
            metrics['detour_factor'] = float(detour_factor)
        else:
            metrics['detour_factor'] = 0.0
        
        return metrics
    
    def compute_carbon_emissions(self, total_km_shared: float, total_km_solo: float) -> Tuple[float, float]:
        """
        Compute carbon emissions.
        
        Args:
            total_km_shared: Total km in ride-sharing scenario
            total_km_solo: Total km if all traveled alone
            
        Returns:
            (emissions_sharing, emissions_solo)
        """
        emissions_sharing = total_km_shared * self.carbon_per_km
        emissions_solo = total_km_solo * self.carbon_per_km
        
        return emissions_sharing, emissions_solo
    
    def compute_vehicle_utilization(self, driver_riders_dict) -> Dict[str, float]:
        """
        Compute vehicle utilization = 1 + avg(riders_per_driver).
        
        Args:
            driver_riders_dict: Dict mapping driver_id -> list of riders
            
        Returns:
            Dict with avg utilization and per-driver stats
        """
        if not driver_riders_dict:
            return {'avg_utilization': 1.0, 'drivers_active': 0}
        
        utilizations = []
        for driver_id, riders in driver_riders_dict.items():
            util = 1.0 + len(riders)  # 1 (driver) + riders
            utilizations.append(util)
        
        return {
            'avg_utilization': float(np.mean(utilizations)),
            'max_utilization': float(np.max(utilizations)),
            'min_utilization': float(np.min(utilizations)),
            'std_utilization': float(np.std(utilizations)) if len(utilizations) > 1 else 0.0,
            'drivers_active': len(driver_riders_dict),
        }
    
    def compute_trip_time_metrics(self, trip_times_sharing: List[float], 
                                  trip_times_solo: List[float]) -> Dict[str, float]:
        """
        Compute trip time metrics.
        
        Args:
            trip_times_sharing: List of trip times with sharing
            trip_times_solo: List of trip times without sharing
            
        Returns:
            Dict with avg times and savings
        """
        return {
            'avg_trip_time_sharing': float(np.mean(trip_times_sharing)) if trip_times_sharing else 0.0,
            'avg_trip_time_solo': float(np.mean(trip_times_solo)) if trip_times_solo else 0.0,
            'avg_time_difference': (float(np.mean(trip_times_solo)) - float(np.mean(trip_times_sharing))) 
                                   if trip_times_sharing and trip_times_solo else 0.0,
        }
    
    def compute_acceptance_rate(self, ride_offers: int, ride_accepts: int) -> float:
        """
        Compute rider acceptance rate.
        
        Args:
            ride_offers: Total ride offers made
            ride_accepts: Total ride accepts/pickups
            
        Returns:
            Acceptance rate in [0, 1]
        """
        if ride_offers == 0:
            return 0.0
        return float(ride_accepts / ride_offers)


class EfficiencyMetrics:
    """Compute efficiency-related metrics"""
    
    @staticmethod
    def compute_efficiency_index(trips_completed: int, avg_distance_saved: float,
                                 total_driver_km: float) -> float:
        """
        Compute efficiency index: E = (trips * avg_saved) / total_driver_km.
        
        Normalized to [0, 1] based on domain analysis.
        
        Args:
            trips_completed: Number of successful rides completed
            avg_distance_saved: Average distance saved per rider
            total_driver_km: Total driver kilometers
            
        Returns:
            Efficiency index in [0, 1]
        """
        if total_driver_km == 0 or trips_completed == 0:
            return 0.0
        
        efficiency_raw = (trips_completed * avg_distance_saved) / total_driver_km
        
        # Normalize to [0, 1] using sigmoid
        efficiency_normalized = 1.0 / (1.0 + np.exp(-efficiency_raw))
        
        return float(efficiency_normalized)
    
    @staticmethod
    def compute_rides_per_km(trips_completed: int, total_driver_km: float) -> float:
        """
        Compute rides per vehicle-km: metric of how many trips per unit distance.
        
        Args:
            trips_completed: Total rides
            total_driver_km: Total driving distance
            
        Returns:
            Rides per km
        """
        if total_driver_km == 0:
            return 0.0
        return float(trips_completed / total_driver_km)
