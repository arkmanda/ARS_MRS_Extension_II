"""
Visualization Module - Generate Publication-Ready Figures

Creates comparison plots between ARS and MRS for all metrics:
- Mobility metrics (distance, time, carbon)
- Efficiency metrics (utilization, acceptance rate)
- Fairness metrics (Gini, Lorenz curves)
- Stability metrics (equilibrium index)
- Social cohesion metrics (networks, reciprocity)
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Tuple
import pandas as pd
import networkx as nx

try:
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots
except Exception:
    go = None
    pio = None
    make_subplots = None


class ComparisonVisualizer:
    """Generate side-by-side ARS vs MRS comparison plots"""
    
    def __init__(self, output_dir: str = "results", dpi: int = 300, figsize: Tuple = (12, 6)):
        """
        Initialize visualizer.
        
        Args:
            output_dir: Directory to save plots
            dpi: Plot resolution
            figsize: Default figure size
        """
        self.output_dir = output_dir
        self.dpi = dpi
        self.figsize = figsize
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style for publication-quality plots
        sns.set_style("whitegrid")
        sns.set_palette("Set2")
        plt.rcParams.update({
            "font.family": "serif",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 10,
            "figure.facecolor": "#f0f0f0",
            "savefig.facecolor": "#f0f0f0",
        })
    
    def plot_metric_comparison(self, ars_results: Dict, mrs_results: Dict,
                              metric_name: str, metric_path: List[str],
                              xlabel: str = "Episodes", ylabel: str = "Values",
                              title: str = None) -> str:
        """
        Plot side-by-side comparison of a metric.
        
        Args:
            ars_results: ARS simulation results dict
            mrs_results: MRS simulation results dict
            metric_name: Name of metric (for filename)
            metric_path: Path to metric in nested dict (e.g., ['social_cohesion', 'reciprocity', 'reciprocity'])
            xlabel: X-axis label
            ylabel: Y-axis label
            title: Plot title
            
        Returns:
            Path to saved plot
        """
        fig, axes = plt.subplots(1, 2, figsize=self.figsize, dpi=self.dpi)
        
        # Extract values from nested dicts
        def get_nested_value(d, path):
            val = d
            for key in path:
                val = val.get(key, {})
            return val
        
        ars_val = get_nested_value(ars_results, metric_path)
        mrs_val = get_nested_value(mrs_results, metric_path)
        
        # Plot ARS
        if isinstance(ars_val, (list, tuple)):
            axes[0].plot(ars_val, marker='o', label='ARS', linewidth=2)
            axes[0].fill_between(range(len(ars_val)), ars_val, alpha=0.3)
        elif isinstance(ars_val, (int, float)):
            axes[0].bar(['ARS'], [ars_val], color='steelblue', alpha=0.7)
        
        axes[0].set_title(f'ARS: {title or metric_name}')
        axes[0].set_xlabel(xlabel)
        axes[0].set_ylabel(ylabel)
        axes[0].grid(True, alpha=0.3)
        
        # Plot MRS
        if isinstance(mrs_val, (list, tuple)):
            axes[1].plot(mrs_val, marker='s', label='MRS', linewidth=2, color='coral')
            axes[1].fill_between(range(len(mrs_val)), mrs_val, alpha=0.3, color='coral')
        elif isinstance(mrs_val, (int, float)):
            axes[1].bar(['MRS'], [mrs_val], color='coral', alpha=0.7)
        
        axes[1].set_title(f'MRS: {title or metric_name}')
        axes[1].set_xlabel(xlabel)
        axes[1].set_ylabel(ylabel)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save
        filename = f"{metric_name}_comparison.png"
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_metric_bar_comparison(self, ars_results: Dict, mrs_results: Dict,
                                  metrics_config: Dict[str, Tuple]) -> str:
        """
        Create multi-metric bar chart comparison.
        
        Args:
            ars_results: ARS results
            mrs_results: MRS results
            metrics_config: Dict of {name: (description, path_list), ...}
            
        Returns:
            Path to saved plot
        """
        metrics = list(metrics_config.keys())
        ars_values = []
        mrs_values = []
        
        for metric in metrics:
            desc, path = metrics_config[metric]
            
            # Extract values
            ars_val = ars_results
            for p in path:
                ars_val = ars_val.get(p, {})
            if isinstance(ars_val, dict):
                ars_val = 0.0
            
            mrs_val = mrs_results
            for p in path:
                mrs_val = mrs_val.get(p, {})
            if isinstance(mrs_val, dict):
                mrs_val = 0.0
            
            ars_values.append(float(ars_val))
            mrs_values.append(float(mrs_val))
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 6), dpi=self.dpi)
        
        x = np.arange(len(metrics))
        width = 0.35
        
        ax.bar(x - width/2, ars_values, width, label='ARS', alpha=0.8, color='steelblue')
        ax.bar(x + width/2, mrs_values, width, label='MRS', alpha=0.8, color='coral')
        
        ax.set_xlabel('Metrics')
        ax.set_ylabel('Values')
        ax.set_title('ARS vs MRS - Key Metrics Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels([metrics_config[m][0] for m in metrics], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        filename = "metrics_bar_comparison.png"
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        return filepath
    
    def plot_social_cohesion_metrics(self, ars_results: Dict, mrs_results: Dict) -> str:
        """
        Plot social cohesion metrics in grid.
        
        Args:
            ars_results: ARS results
            mrs_results: MRS results
            
        Returns:
            Path to saved plot
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10), dpi=self.dpi)
        
        # Define metrics to plot
        metrics = [
            ('Reciprocity', ['social_cohesion', 'reciprocity', 'reciprocity']),
            ('Avg Degree of Separation', ['social_cohesion', 'degree_of_separation', 'avg_degree_of_separation']),
            ('Clustering Coefficient', ['social_cohesion', 'clustering', 'avg_clustering_coefficient']),
            ('Giant Component Ratio', ['social_cohesion', 'components', 'giant_component_ratio']),
            ('Num Components', ['social_cohesion', 'components', 'num_components']),
            ('Assortativity', ['social_cohesion', 'assortativity', 'assortativity_coefficient']),
        ]
        
        axes = axes.flatten()
        
        for ax, (name, path) in zip(axes, metrics):
            # Extract values
            ars_val = ars_results
            for p in path:
                ars_val = ars_val.get(p, 0)
            
            mrs_val = mrs_results
            for p in path:
                mrs_val = mrs_val.get(p, 0)
            
            # Plot
            values = [float(ars_val), float(mrs_val)]
            colors = ['steelblue', 'coral']
            models = ['ARS', 'MRS']
            
            ax.bar(models, values, color=colors, alpha=0.7)
            ax.set_title(name)
            ax.set_ylabel('Value')
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('Social Cohesion Metrics Comparison', fontsize=14, y=1.00)
        plt.tight_layout()
        
        filename = "social_cohesion_comparison.png"
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=self.dpi, bbox_inches='tight')
        plt.close()
        
        return filepath

    def plot_original_style_six_panel(self, ars_results: Dict, mrs_results: Dict) -> str:
        """Create original-style 2x3 panel used in the ARS paper plots."""
        ars = ars_results.get("episode_metrics", {})
        mrs = mrs_results.get("episode_metrics", {})

        days = np.arange(1, len(ars.get("episode", [])) + 1)
        if len(days) == 0:
            return ""

        # Use ARS no-sharing baseline for both models to mirror original layout.
        no_sharing_distance = np.array(ars.get("total_distance_no_sharing", []), dtype=float)
        no_sharing_agent_distance = np.array(ars.get("avg_per_agent_distance_no_sharing", []), dtype=float)
        no_sharing_trip_time = np.array(ars.get("avg_trip_time_no_sharing", []), dtype=float)

        ars_total = np.array(ars.get("total_distance_sharing", []), dtype=float)
        mrs_total = np.array(mrs.get("total_distance_sharing", []), dtype=float)
        ars_agent = np.array(ars.get("avg_per_agent_distance_sharing", []), dtype=float)
        mrs_agent = np.array(mrs.get("avg_per_agent_distance_sharing", []), dtype=float)
        ars_trip = np.array(ars.get("avg_trip_time_sharing", []), dtype=float)
        mrs_trip = np.array(mrs.get("avg_trip_time_sharing", []), dtype=float)
        ars_util = np.array(ars.get("avg_vehicle_utilization", []), dtype=float)
        mrs_util = np.array(mrs.get("avg_vehicle_utilization", []), dtype=float)
        ars_alt = np.array(ars.get("avg_altruism", []), dtype=float)
        mrs_alt = np.array(mrs.get("avg_altruism", []), dtype=float)
        ars_detour = np.array(ars.get("avg_driver_detour_factor", []), dtype=float)
        mrs_detour = np.array(mrs.get("avg_driver_detour_factor", []), dtype=float)

        fig, axes = plt.subplots(3, 2, figsize=(14, 16), dpi=self.dpi)
        axes = axes.flatten()

        # Panel 1: Daily total distance
        axes[0].plot(days, ars_total, color="blue", linewidth=1.8, label="ARS (MADDPG)")
        axes[0].plot(days, mrs_total, color="green", linestyle="--", linewidth=1.8, label="MRS")
        axes[0].plot(days, no_sharing_distance, color="red", linestyle=(0, (4, 3)), linewidth=1.6, label="No Sharing")
        axes[0].set_title("Daily Distance: Sharing vs No Sharing")
        axes[0].set_xlabel("Day")
        axes[0].set_ylabel("Total Distance (km)")
        axes[0].grid(True, alpha=0.25)
        axes[0].legend(fontsize=8)

        # Panel 2: Per-agent distance
        axes[1].plot(days, ars_agent, color="blue", linewidth=1.8, label="ARS (MADDPG)")
        axes[1].plot(days, mrs_agent, color="green", linestyle="--", linewidth=1.8, label="MRS")
        axes[1].plot(days, no_sharing_agent_distance, color="red", linestyle=(0, (4, 3)), linewidth=1.6, label="No Sharing")
        axes[1].set_title("Average Per-Agent Daily Distance")
        axes[1].set_xlabel("Day")
        axes[1].set_ylabel("Distance per Agent (km)")
        axes[1].grid(True, alpha=0.25)
        axes[1].legend(fontsize=8)

        # Panel 3: Trip duration
        axes[2].plot(days, ars_trip, color="blue", linewidth=1.8, label="ARS (MADDPG)")
        axes[2].plot(days, mrs_trip, color="green", linestyle="--", linewidth=1.8, label="MRS")
        axes[2].plot(days, no_sharing_trip_time, color="red", linestyle=(0, (4, 3)), linewidth=1.6, label="No Sharing")
        axes[2].set_title("Average Trip Duration Comparison")
        axes[2].set_xlabel("Day")
        axes[2].set_ylabel("Trip Time (min)")
        axes[2].grid(True, alpha=0.25)
        axes[2].legend(fontsize=8)

        # Panel 4: Utilization
        axes[3].plot(days, ars_util, color="blue", linewidth=1.8, label="ARS (MADDPG)")
        axes[3].plot(days, mrs_util, color="green", linestyle="--", linewidth=1.8, label="MRS")
        axes[3].set_title("Vehicle Utilization")
        axes[3].set_xlabel("Day")
        axes[3].set_ylabel("Utilization Rate")
        axes[3].grid(True, alpha=0.25)
        axes[3].legend(fontsize=8)

        # Panel 5: Altruism
        axes[4].plot(days, ars_alt, color="blue", linewidth=1.8, label="ARS (MADDPG)")
        axes[4].plot(days, mrs_alt, color="green", linestyle="--", linewidth=1.8, label="MRS")
        axes[4].set_title("Agent Altruism Evolution")
        axes[4].set_xlabel("Day")
        axes[4].set_ylabel("Altruism Score")
        axes[4].grid(True, alpha=0.25)
        axes[4].legend(fontsize=8)

        # Panel 6: Detour factor
        axes[5].plot(days, ars_detour, color="blue", linewidth=1.8, label="ARS (MADDPG)")
        axes[5].plot(days, mrs_detour, color="green", linestyle="--", linewidth=1.8, label="MRS")
        axes[5].set_title("Driver Detour Factor")
        axes[5].set_xlabel("Day")
        axes[5].set_ylabel("Detour Factor")
        axes[5].grid(True, alpha=0.25)
        axes[5].legend(fontsize=8)

        plt.tight_layout()
        filepath = os.path.join(self.output_dir, "original_style_six_panel_comparison.png")
        plt.savefig(filepath, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        return filepath

    def _plot_single_series_comparison(self, days, ars_vals, mrs_vals, no_sharing_vals,
                                       title, ylabel, filename):
        fig, ax = plt.subplots(figsize=(10, 6), dpi=self.dpi)
        ax.plot(days, ars_vals, color="blue", linewidth=1.8, label="ARS (MADDPG)")
        ax.plot(days, mrs_vals, color="green", linestyle="--", linewidth=1.8, label="MRS")
        if no_sharing_vals is not None and len(no_sharing_vals) == len(days):
            ax.plot(days, no_sharing_vals, color="red", linestyle=(0, (4, 3)), linewidth=1.6, label="No Sharing")
        ax.set_title(title)
        ax.set_xlabel("Day")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.legend()
        plt.tight_layout()
        out = os.path.join(self.output_dir, filename)
        plt.savefig(out, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        return out

    def plot_individual_core_metrics(self, ars_results: Dict, mrs_results: Dict) -> List[str]:
        """Generate each core metric plot as its own image."""
        ars = ars_results.get("episode_metrics", {})
        mrs = mrs_results.get("episode_metrics", {})
        days = np.arange(1, len(ars.get("episode", [])) + 1)
        if len(days) == 0:
            return []

        outputs = []
        outputs.append(self._plot_single_series_comparison(
            days,
            np.array(ars.get("total_distance_sharing", []), dtype=float),
            np.array(mrs.get("total_distance_sharing", []), dtype=float),
            np.array(ars.get("total_distance_no_sharing", []), dtype=float),
            "Daily Distance: Sharing vs No Sharing",
            "Total Distance (km)",
            "daily_distance_comparison.png",
        ))
        outputs.append(self._plot_single_series_comparison(
            days,
            np.array(ars.get("avg_per_agent_distance_sharing", []), dtype=float),
            np.array(mrs.get("avg_per_agent_distance_sharing", []), dtype=float),
            np.array(ars.get("avg_per_agent_distance_no_sharing", []), dtype=float),
            "Average Per-Agent Daily Distance",
            "Distance per Agent (km)",
            "avg_per_agent_distance_comparison.png",
        ))
        outputs.append(self._plot_single_series_comparison(
            days,
            np.array(ars.get("avg_trip_time_sharing", []), dtype=float),
            np.array(mrs.get("avg_trip_time_sharing", []), dtype=float),
            np.array(ars.get("avg_trip_time_no_sharing", []), dtype=float),
            "Average Trip Duration Comparison",
            "Trip Time (min)",
            "trip_duration_comparison.png",
        ))
        outputs.append(self._plot_single_series_comparison(
            days,
            np.array(ars.get("avg_vehicle_utilization", []), dtype=float),
            np.array(mrs.get("avg_vehicle_utilization", []), dtype=float),
            None,
            "Vehicle Utilization",
            "Utilization Rate",
            "vehicle_utilization_comparison.png",
        ))
        outputs.append(self._plot_single_series_comparison(
            days,
            np.array(ars.get("avg_altruism", []), dtype=float),
            np.array(mrs.get("avg_altruism", []), dtype=float),
            None,
            "Agent Altruism Evolution",
            "Altruism Score",
            "altruism_evolution_comparison.png",
        ))
        outputs.append(self._plot_single_series_comparison(
            days,
            np.array(ars.get("avg_driver_detour_factor", []), dtype=float),
            np.array(mrs.get("avg_driver_detour_factor", []), dtype=float),
            None,
            "Driver Detour Factor",
            "Detour Factor",
            "detour_factor_comparison.png",
        ))

        # Rider acceptance comparison
        outputs.append(self._plot_single_series_comparison(
            days,
            np.array(ars.get("rider_acceptance_rate_percent", []), dtype=float),
            np.array(mrs.get("rider_acceptance_rate_percent", []), dtype=float),
            None,
            "Rider Acceptance Rate Comparison",
            "Rider Acceptance Rate (%)",
            "rider_acceptance_rate_comparison.png",
        ))

        return outputs

    def plot_traffic_reduction(self, ars_results: Dict, mrs_results: Dict) -> List[str]:
        """Create ARS-vs-MRS traffic density reduction visualizations."""
        out_files = []

        ars_traffic = ars_results.get("traffic_density", {})
        mrs_traffic = mrs_results.get("traffic_density", {})
        ars_yes = np.array(ars_traffic.get("with_sharing", []), dtype=float)
        mrs_yes = np.array(mrs_traffic.get("with_sharing", []), dtype=float)

        if ars_yes.size > 0 and mrs_yes.size > 0:
            ars_total = float(np.sum(ars_yes))
            mrs_total = float(np.sum(mrs_yes))

            # Choose better model (lower traffic density) and compute reduction map.
            if ars_total <= mrs_total:
                better_name = "ARS"
                better_map = ars_yes
                worse_name = "MRS"
                worse_map = mrs_yes
            else:
                better_name = "MRS"
                better_map = mrs_yes
                worse_name = "ARS"
                worse_map = ars_yes

            reduction_map = worse_map - better_map
            reduction_pct = ((float(np.sum(worse_map)) - float(np.sum(better_map))) / float(np.sum(worse_map)) * 100.0) if np.sum(worse_map) > 0 else 0.0

            fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), dpi=self.dpi)
            fig.patch.set_facecolor("#f0f0f0")

            xtick_vals = np.arange(0, ars_yes.shape[1], max(1, ars_yes.shape[1] // 5))
            ytick_vals = np.arange(0, ars_yes.shape[0], max(1, ars_yes.shape[0] // 5))

            max_density = float(max(np.max(ars_yes), np.max(mrs_yes))) if ars_yes.size and mrs_yes.size else None

            hm1 = sns.heatmap(ars_yes, cmap="Reds", ax=axes[0], cbar=True,
                              vmin=0.0, vmax=max_density,
                              cbar_kws={"shrink": 0.86, "pad": 0.015, "fraction": 0.046})
            axes[0].set_facecolor("#f4f4f4")
            axes[0].set_title("(a) Traffic Density with ARS", fontsize=11, fontweight="bold")
            axes[0].set_xlabel("Grid X", fontsize=10, fontweight="bold")
            axes[0].set_ylabel("Grid Y", fontsize=10, fontweight="bold")
            axes[0].set_xticks(xtick_vals + 0.5)
            axes[0].set_xticklabels(xtick_vals)
            axes[0].set_yticks(ytick_vals + 0.5)
            axes[0].set_yticklabels(ytick_vals)
            axes[0].tick_params(labelsize=9)
            hm1.collections[0].colorbar.set_label("Vehicle Density", rotation=270, labelpad=12, fontweight="bold")
            hm1.collections[0].colorbar.ax.tick_params(labelsize=8)

            hm2 = sns.heatmap(mrs_yes, cmap="Reds", ax=axes[1], cbar=True,
                              vmin=0.0, vmax=max_density,
                              cbar_kws={"shrink": 0.86, "pad": 0.015, "fraction": 0.046})
            axes[1].set_facecolor("#f4f4f4")
            axes[1].set_title("(b) Traffic Density with MRS", fontsize=11, fontweight="bold")
            axes[1].set_xlabel("Grid X", fontsize=10, fontweight="bold")
            axes[1].set_ylabel("Grid Y", fontsize=10, fontweight="bold")
            axes[1].set_xticks(xtick_vals + 0.5)
            axes[1].set_xticklabels(xtick_vals)
            axes[1].set_yticks(ytick_vals + 0.5)
            axes[1].set_yticklabels(ytick_vals)
            axes[1].tick_params(labelsize=9)
            hm2.collections[0].colorbar.set_label("Vehicle Density", rotation=270, labelpad=12, fontweight="bold")
            hm2.collections[0].colorbar.ax.tick_params(labelsize=8)

            vmax = float(np.max(np.abs(reduction_map))) if reduction_map.size > 0 else 1.0
            hm3 = sns.heatmap(reduction_map, cmap="RdYlGn", center=0.0, vmin=-vmax, vmax=vmax,
                              ax=axes[2], cbar=True,
                              cbar_kws={"shrink": 0.86, "pad": 0.015, "fraction": 0.046})
            axes[2].set_facecolor("#f4f4f4")
            axes[2].set_title("(c) Traffic Density Reduction", fontsize=11, fontweight="bold")
            axes[2].set_xlabel("Grid X", fontsize=10, fontweight="bold")
            axes[2].set_ylabel("Grid Y", fontsize=10, fontweight="bold")
            axes[2].set_xticks(xtick_vals + 0.5)
            axes[2].set_xticklabels(xtick_vals)
            axes[2].set_yticks(ytick_vals + 0.5)
            axes[2].set_yticklabels(ytick_vals)
            axes[2].tick_params(labelsize=9)
            hm3.collections[0].colorbar.set_label("Density Change", rotation=270, labelpad=12, fontweight="bold")
            hm3.collections[0].colorbar.ax.tick_params(labelsize=8)

            fig.text(
                0.5,
                0.02,
                f"Overall Traffic Reduction ({better_name} over {worse_name}): {reduction_pct:.1f}%",
                ha="center",
                fontsize=12,
                color="navy",
                fontstyle="italic",
                fontweight="bold",
                bbox=dict(facecolor="#e8e8e8", edgecolor="#808080", boxstyle="round,pad=0.25"),
            )

            plt.tight_layout(rect=[0, 0.07, 1, 1], w_pad=1.0)
            panel_path = os.path.join(self.output_dir, "traffic_density_ars_vs_mrs_reduction_panel.png")
            plt.savefig(panel_path, dpi=self.dpi, bbox_inches="tight")
            plt.close()
            out_files.append(panel_path)

        # Traffic reduction percentage comparison over episodes
        ars_series = np.array(ars_results.get("episode_metrics", {}).get("traffic_reduction_percent", []), dtype=float)
        mrs_series = np.array(mrs_results.get("episode_metrics", {}).get("traffic_reduction_percent", []), dtype=float)
        n = min(len(ars_series), len(mrs_series))
        if n > 0:
            days = np.arange(1, n + 1)
            fig, ax = plt.subplots(figsize=(10, 6), dpi=self.dpi)
            ax.plot(days, ars_series[:n], color="blue", linewidth=1.8, label="ARS")
            ax.plot(days, mrs_series[:n], color="green", linestyle="--", linewidth=1.8, label="MRS")
            ax.set_title("Traffic Reduction Comparison")
            ax.set_xlabel("Day")
            ax.set_ylabel("Traffic Reduction (%)")
            ax.grid(True, alpha=0.25)
            ax.legend()
            plt.tight_layout()
            fp = os.path.join(self.output_dir, "traffic_reduction_comparison.png")
            plt.savefig(fp, dpi=self.dpi, bbox_inches="tight")
            plt.close()
            out_files.append(fp)

        return out_files

    def plot_multidimensional_lorenz_surface(self, ars_results: Dict, mrs_results: Dict) -> List[str]:
        """Generate multidimensional Lorenz surfaces (distance benefit vs traffic benefit)."""
        out_files = []

        def compute_surface(metrics: Dict[str, List[float]]):
            dist_benefit = np.maximum(
                np.array(metrics.get("total_distance_no_sharing", []), dtype=float)
                - np.array(metrics.get("total_distance_sharing", []), dtype=float),
                0.0,
            )
            traffic_benefit = np.maximum(np.array(metrics.get("traffic_reduction_percent", []), dtype=float), 0.0)
            n = min(len(dist_benefit), len(traffic_benefit))
            if n == 0:
                return None

            dist_sorted = np.sort(dist_benefit[:n])
            traf_sorted = np.sort(traffic_benefit[:n])
            dist_norm = dist_sorted / (dist_sorted.sum() + 1e-12)
            traf_norm = traf_sorted / (traf_sorted.sum() + 1e-12)
            cdist = np.cumsum(dist_norm)
            ctraf = np.cumsum(traf_norm)
            x = np.insert(cdist, 0, 0.0)
            y = np.insert(ctraf, 0, 0.0)
            z = np.maximum.outer(np.linspace(0, 1, len(x)), np.linspace(0, 1, len(y)))
            X, Y = np.meshgrid(x, y)
            return X, Y, z

        for model_name, results in [("ars", ars_results), ("mrs", mrs_results)]:
            surf = compute_surface(results.get("episode_metrics", {}))
            if surf is None:
                continue
            X, Y, Z = surf

            # 45-degree reference plane (perfect-equality style reference).
            Z_ref = (X + Y) / 2.0

            # Static surface
            fig = plt.figure(figsize=(10, 8), dpi=self.dpi)
            fig.patch.set_facecolor("#f0f0f0")
            ax = fig.add_subplot(111, projection='3d')
            ax.set_facecolor("#f0f0f0")
            surf_plot = ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.95, linewidth=0, antialiased=True)
            ax.plot_surface(X, Y, Z_ref, color='red', alpha=0.30, linewidth=0)
            ax.set_title("Lorenz Surface", fontweight="bold", pad=12)
            ax.set_xlabel("Cumulative Share of Benefits (Traffic)", labelpad=10)
            ax.set_ylabel("Cumulative Share of Benefits (Distance)", labelpad=12)
            ax.set_zlabel("Cumulative Share of Population", labelpad=8)
            ax.view_init(elev=28, azim=-72)
            ax.grid(True, alpha=0.2)
            ax.xaxis.set_pane_color((0.84, 0.86, 0.90, 0.55))
            ax.yaxis.set_pane_color((0.84, 0.86, 0.90, 0.55))
            ax.zaxis.set_pane_color((0.84, 0.86, 0.90, 0.55))
            cbar = fig.colorbar(surf_plot, ax=ax, shrink=0.78, pad=0.05)
            cbar.set_label("Cumulative Population Share", fontsize=9)
            cbar.ax.tick_params(labelsize=8)
            plt.tight_layout()
            png_path = os.path.join(self.output_dir, f"multidimensional_lorenz_surface_{model_name}.png")
            plt.savefig(png_path, dpi=self.dpi, bbox_inches='tight')
            plt.close()
            out_files.append(png_path)

            # Interactive surface
            if go is not None:
                fig_i = go.Figure(data=[
                    go.Surface(x=X, y=Y, z=Z, colorscale='Viridis', name='Lorenz Surface', showscale=True),
                    go.Surface(
                        x=X,
                        y=Y,
                        z=Z_ref,
                        name='45° Reference Plane',
                        showscale=False,
                        opacity=0.25,
                        colorscale=[[0.0, 'rgba(220,40,40,0.55)'], [1.0, 'rgba(220,40,40,0.55)']],
                    ),
                ])
                fig_i.update_layout(
                    title=f"Multidimensional Lorenz Surface ({model_name.upper()})",
                    scene=dict(
                        xaxis_title="Cumulative Share of Benefits (Distance)",
                        yaxis_title="Cumulative Share of Benefits (Traffic)",
                        zaxis_title="Cumulative Share of Population",
                    ),
                )
                html_path = os.path.join(self.output_dir, f"multidimensional_lorenz_surface_{model_name}.html")
                fig_i.write_html(html_path)
                out_files.append(html_path)

        return out_files

    def plot_interactive_social_cohesion(self, ars_results: Dict, mrs_results: Dict) -> List[str]:
        """Create interactive social cohesion and knittedness visualizations."""
        out_files = []

        ars_ep = ars_results.get("social_cohesion_episode", {})
        mrs_ep = mrs_results.get("social_cohesion_episode", {})

        def _shared_series(metric_key: str):
            ars_vals = np.array(ars_ep.get(metric_key, []), dtype=float)
            mrs_vals = np.array(mrs_ep.get(metric_key, []), dtype=float)
            n_local = min(len(ars_vals), len(mrs_vals))
            if n_local <= 0:
                return None, None, 0
            return ars_vals[:n_local], mrs_vals[:n_local], n_local

        available_lengths = []
        for key in [
            "reciprocity",
            "avg_degree_of_separation",
            "clustering",
            "giant_component_ratio",
            "global_efficiency",
            "directed_density",
        ]:
            _, _, n_local = _shared_series(key)
            if n_local > 0:
                available_lengths.append(n_local)

        n = min(available_lengths) if available_lengths else 0
        if n > 0:
            days = np.arange(1, n + 1)
            ars_recip, mrs_recip, _ = _shared_series("reciprocity")
            ars_dos, mrs_dos, _ = _shared_series("avg_degree_of_separation")
            ars_cluster, mrs_cluster, _ = _shared_series("clustering")
            ars_giant, mrs_giant, _ = _shared_series("giant_component_ratio")
            ars_eff, mrs_eff, _ = _shared_series("global_efficiency")

            # Static knittedness plot (lower degree of separation => more close-knit)
            fig, ax = plt.subplots(figsize=(10, 6), dpi=self.dpi)
            ax.plot(days, ars_dos, color="blue", linewidth=1.8, label="ARS Avg Degree of Separation")
            ax.plot(days, mrs_dos, color="green", linestyle="--", linewidth=1.8, label="MRS Avg Degree of Separation")
            ax.set_title("Social Knittedness Over Time (Lower is Better)")
            ax.set_xlabel("Day")
            ax.set_ylabel("Average Degree of Separation")
            ax.grid(True, alpha=0.25)
            ax.legend()
            plt.tight_layout()
            png_path = os.path.join(self.output_dir, "social_knittedness_degree_of_separation.png")
            plt.savefig(png_path, dpi=self.dpi, bbox_inches='tight')
            plt.close()
            out_files.append(png_path)

            # Rich static cohesion panel
            fig_rich, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=self.dpi)
            axes = axes.flatten()
            panel_data = [
                ("Reciprocity", ars_recip, mrs_recip, "higher better"),
                ("Avg Degree of Separation", ars_dos, mrs_dos, "lower better"),
                ("Clustering", ars_cluster, mrs_cluster, "higher better"),
                ("Global Efficiency", ars_eff, mrs_eff, "higher better"),
            ]
            for idx, (title, ars_vals, mrs_vals, note) in enumerate(panel_data):
                if ars_vals is None or mrs_vals is None:
                    continue
                axes[idx].plot(days, ars_vals, color="blue", linewidth=1.8, label="ARS")
                axes[idx].plot(days, mrs_vals, color="green", linestyle="--", linewidth=1.8, label="MRS")
                axes[idx].set_title(f"{title} ({note})")
                axes[idx].set_xlabel("Day")
                axes[idx].set_ylabel("Value")
                axes[idx].grid(True, alpha=0.25)
                axes[idx].legend(fontsize=8)
            plt.tight_layout()
            rich_png_path = os.path.join(self.output_dir, "social_cohesion_rich_panel.png")
            plt.savefig(rich_png_path, dpi=self.dpi, bbox_inches='tight')
            plt.close()
            out_files.append(rich_png_path)

            if go is not None and make_subplots is not None:
                fig_i = make_subplots(
                    rows=2,
                    cols=2,
                    subplot_titles=(
                        "Reciprocity",
                        "Avg Degree of Separation",
                        "Clustering",
                        "Giant Component Ratio",
                    ),
                )
                subplot_series = [
                    (ars_recip, mrs_recip),
                    (ars_dos, mrs_dos),
                    (ars_cluster, mrs_cluster),
                    (ars_giant, mrs_giant),
                ]
                positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
                for (ars_vals, mrs_vals), (row, col) in zip(subplot_series, positions):
                    if ars_vals is None or mrs_vals is None:
                        continue
                    fig_i.add_trace(
                        go.Scatter(x=days, y=ars_vals, mode='lines+markers', name='ARS', legendgroup='ARS', showlegend=(row == 1 and col == 1)),
                        row=row,
                        col=col,
                    )
                    fig_i.add_trace(
                        go.Scatter(x=days, y=mrs_vals, mode='lines+markers', name='MRS', legendgroup='MRS', showlegend=(row == 1 and col == 1)),
                        row=row,
                        col=col,
                    )

                fig_i.update_layout(
                    title='Interactive Social Cohesion Dashboard',
                    height=760,
                    legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0.0),
                )
                html_path = os.path.join(self.output_dir, "interactive_social_cohesion_dashboard.html")
                fig_i.write_html(html_path)
                out_files.append(html_path)

        # Interactive network graph for each model
        if go is not None:
            for model_name, results in [("ars", ars_results), ("mrs", mrs_results)]:
                graph_data = results.get("interaction_graph", {})
                nodes = graph_data.get("nodes", [])
                edges = graph_data.get("edges", [])
                if not nodes:
                    continue

                G = nx.DiGraph()
                for nnode in nodes:
                    G.add_node(
                        nnode['id'],
                        altruism=float(nnode.get('altruism', 0.5)),
                        wealth=float(nnode.get('wealth', 0.0)),
                    )
                for edge in edges:
                    G.add_edge(
                        edge['source'],
                        edge['target'],
                        weight=float(edge.get('weight', 1.0)),
                        altruism_avg=float(edge.get('altruism_avg', 0.5)),
                    )

                pos = nx.spring_layout(G, seed=42)
                edge_x = []
                edge_y = []
                for u, v in G.edges():
                    x0, y0 = pos[u]
                    x1, y1 = pos[v]
                    edge_x += [x0, x1, None]
                    edge_y += [y0, y1, None]

                edge_trace = go.Scatter(
                    x=edge_x, y=edge_y,
                    line=dict(width=0.5, color='#888'),
                    hoverinfo='none',
                    mode='lines'
                )

                node_x = []
                node_y = []
                degrees = []
                for nnode in G.nodes():
                    x, y = pos[nnode]
                    node_x.append(x)
                    node_y.append(y)
                    weighted_degree = sum(float(data.get('weight', 1.0)) for _, _, data in G.edges(nnode, data=True))
                    degrees.append(weighted_degree)

                node_trace = go.Scatter(
                    x=node_x, y=node_y,
                    mode='markers',
                    hoverinfo='text',
                    marker=dict(
                        showscale=True,
                        colorscale='Viridis',
                        size=10,
                        color=degrees,
                        colorbar=dict(title='Weighted Degree')
                    ),
                    text=[
                        f"Agent {nnode}<br>Weighted Degree: {deg:.2f}<br>Altruism: {G.nodes[nnode].get('altruism', 0.5):.3f}<br>Wealth: {G.nodes[nnode].get('wealth', 0.0):.3f}"
                        for nnode, deg in zip(G.nodes(), degrees)
                    ]
                )

                fig_n = go.Figure(data=[edge_trace, node_trace])
                fig_n.update_layout(
                    title=f'Interactive Social Interaction Graph ({model_name.upper()})',
                    showlegend=False,
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                )
                html_path = os.path.join(self.output_dir, f"interactive_social_network_{model_name}.html")
                fig_n.write_html(html_path)
                out_files.append(html_path)

        return out_files


def create_comparison_plots(ars_results_file: str, mrs_results_file: str, 
                          output_dir: str = "results/plots"):
    """
    Generate all comparison plots.
    
    Args:
        ars_results_file: Path to ARS simulation results JSON
        mrs_results_file: Path to MRS simulation results JSON
        output_dir: Output directory for plots
    """
    print(f"\n[*] Creating comparison plots...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load results
    with open(ars_results_file) as f:
        ars_results = json.load(f)
    with open(mrs_results_file) as f:
        mrs_results = json.load(f)
    
    # Create visualizer
    vis = ComparisonVisualizer(output_dir)
    
    # Separate core transport and behavior plots (one image per metric)
    for path in vis.plot_individual_core_metrics(ars_results, mrs_results):
        print(f"[✓] Created {path}")

    # Traffic reduction plots and heatmaps
    for path in vis.plot_traffic_reduction(ars_results, mrs_results):
        print(f"[✓] Created {path}")

    # Multidimensional Lorenz surfaces (static + interactive)
    for path in vis.plot_multidimensional_lorenz_surface(ars_results, mrs_results):
        print(f"[✓] Created {path}")

    # Interactive social cohesion / knittedness / network graph views
    for path in vis.plot_interactive_social_cohesion(ars_results, mrs_results):
        print(f"[✓] Created {path}")

    # Keep a compact social summary bar chart as optional supplementary figure.
    metrics_config = {
        'Reciprocity': ('Reciprocity', ['social_cohesion', 'reciprocity', 'reciprocity']),
        'Clustering': ('Clustering', ['social_cohesion', 'clustering', 'avg_clustering_coefficient']),
        'Giant Comp.': ('Giant Component', ['social_cohesion', 'components', 'giant_component_ratio']),
    }
    plot2 = vis.plot_metric_bar_comparison(ars_results, mrs_results, metrics_config)
    print(f"[✓] Created {plot2}")
    
    print(f"[✓] All plots saved to {output_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--ars-results", type=str, required=True)
    parser.add_argument("--mrs-results", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="results/plots")
    
    args = parser.parse_args()
    
    create_comparison_plots(args.ars_results, args.mrs_results, args.output_dir)
