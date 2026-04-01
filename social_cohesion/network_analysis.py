"""
Social Cohesion Analysis Module

Computes network-based metrics from ride-sharing interaction graphs:
- Reciprocity: fraction of mutual driver-rider relationships
- Average degree of separation: mean shortest path length
- Clustering coefficient: local transitivity
- Connected components: component structure and giant component ratio
- Assortativity: homophily by altruism score

These metrics measure how ride-sharing creates or reinforces social structures.
"""

import numpy as np
from typing import Dict, List, Set, Tuple, Any, Optional
from collections import defaultdict, deque
import networkx as nx


class InteractionGraph:
    """
    Build and analyze directed temporal interaction graph from ride-sharing events.
    
    Nodes: Agents
    Directed edges: (driver_i → rider_j) when driver i picks up rider j
    Weighted by: number of interactions, altruism scores, wealth
    """
    
    def __init__(self, num_agents: int):
        """
        Initialize interaction graph.
        
        Args:
            num_agents: Total number of agents
        """
        self.num_agents = num_agents
        self.graph = nx.DiGraph()  # Directed graph
        
        # Add all agents as nodes
        for i in range(num_agents):
            self.graph.add_node(i)
        
        # Track edges with multiplicity
        self.edge_counts = defaultdict(int)  # (i, j) -> count
        self.agent_roles = {}  # agent_id -> last_role (driver/rider)
        self.agent_altruism = {}  # agent_id -> altruism_score
        self.agent_wealth = {}  # agent_id -> latest wealth
    
    def add_interaction(
        self,
        driver_id: int,
        rider_id: int,
        altruism_score: float = 0.5,
        driver_altruism: Optional[float] = None,
        rider_altruism: Optional[float] = None,
        driver_wealth: Optional[float] = None,
        rider_wealth: Optional[float] = None,
    ):
        """
        Record a driver-rider interaction.
        
        Args:
            driver_id: Index of driver
            rider_id: Index of rider
            altruism_score: Fallback altruism score used if role-specific values are missing
            driver_altruism: Optional driver altruism
            rider_altruism: Optional rider altruism
            driver_wealth: Optional driver wealth
            rider_wealth: Optional rider wealth
        """
        # Add edge if doesn't exist
        if not self.graph.has_edge(driver_id, rider_id):
            self.graph.add_edge(driver_id, rider_id, weight=0, altruism_sum=0.0)
        
        # Update edge weight and altruism tracking
        self.edge_counts[(driver_id, rider_id)] += 1
        edge_data = self.graph.get_edge_data(driver_id, rider_id)
        edge_data['weight'] = self.edge_counts[(driver_id, rider_id)]
        edge_altruism = float(rider_altruism if rider_altruism is not None else altruism_score)
        edge_data['altruism_sum'] = edge_data.get('altruism_sum', 0.0) + edge_altruism
        edge_data['altruism_avg'] = edge_data['altruism_sum'] / edge_data['weight']
        
        # Track roles
        self.agent_roles[driver_id] = 'driver'
        self.agent_roles[rider_id] = 'rider'
        
        # Track altruism
        self.agent_altruism[driver_id] = float(driver_altruism if driver_altruism is not None else altruism_score)
        self.agent_altruism[rider_id] = float(rider_altruism if rider_altruism is not None else altruism_score)

        if driver_wealth is not None:
            self.agent_wealth[driver_id] = float(driver_wealth)
        if rider_wealth is not None:
            self.agent_wealth[rider_id] = float(rider_wealth)

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        """Convert numeric output to finite Python float."""
        try:
            v = float(value)
            return v if np.isfinite(v) else default
        except Exception:
            return default
    
    def compute_reciprocity(self) -> Dict[str, float]:
        """
        Compute reciprocity metrics.
        
        Reciprocity: fraction of mutual edges (i ↔ j) in directed graph.
        Measures balance/symmetry in who drives for whom.
        
        Returns:
            Dict with:
            - reciprocity: Overall reciprocity score [0, 1]
            - num_mutual_pairs: Count of mutual (i, j) and (j, i) pairs
            - num_directed_pairs: Total directed edges
        """
        all_edges = set(self.graph.edges())
        total_edges = len(all_edges)
        mutual_pairs = sum(1 for (i, j) in all_edges if i < j and self.graph.has_edge(j, i))
        
        # Avoid division by zero
        if total_edges == 0:
            return {
                'reciprocity': 0.0,
                'num_mutual_pairs': 0,
                'num_directed_pairs': 0,
            }
        
        reciprocity = nx.reciprocity(self.graph)
        reciprocity = self._safe_float(reciprocity, default=0.0)
        mutual_edge_fraction = (2.0 * mutual_pairs) / total_edges if total_edges > 0 else 0.0
        
        return {
            'reciprocity': float(reciprocity),
            'num_mutual_pairs': int(mutual_pairs),
            'num_directed_pairs': int(total_edges),
            'mutual_edge_fraction': float(mutual_edge_fraction),
        }
    
    def compute_degree_of_separation(self) -> Dict[str, float]:
        """
        Compute average shortest path length (degree of separation).
        
        For each pair of nodes, find shortest path. Average over all pairs.
        Measures how connected the ride-sharing network is.
        
        Returns:
            Dict with:
            - avg_degree_of_separation: Average shortest path length
            - max_degree_of_separation: Maximum value (graph diameter)
            - fraction_connected: Fraction of agent pairs in same component
        """
        # For directed graphs, use underlying undirected version
        undirected_g = self.graph.to_undirected()
        
        # Get connected components
        components = list(nx.connected_components(undirected_g))
        if not components:
            return {
                'avg_degree_of_separation': 0.0,
                'max_degree_of_separation': 0,
                'fraction_connected': 0.0,
            }

        largest_cc = max(components, key=len)
        
        # Compute shortest paths in largest connected component
        subgraph = undirected_g.subgraph(largest_cc)
        
        if len(subgraph.nodes()) < 2:
            return {
                'avg_degree_of_separation': 0.0,
                'max_degree_of_separation': 0,
                'fraction_connected': 0.0,
            }
        
        path_lengths = []
        for source in subgraph.nodes():
            lengths = nx.single_source_shortest_path_length(subgraph, source)
            for target, distance in lengths.items():
                if source < target:  # Avoid counting twice
                    path_lengths.append(distance)
        
        avg_path_length = float(np.mean(path_lengths)) if path_lengths else 0.0
        max_path_length = max(path_lengths) if path_lengths else 0
        
        # Fraction of connected node pairs across all components.
        n_nodes = len(undirected_g.nodes())
        total_pairs = (n_nodes * (n_nodes - 1)) / 2
        connected_pairs = sum((len(c) * (len(c) - 1)) / 2 for c in components)
        fraction_connected = (connected_pairs / total_pairs) if total_pairs > 0 else 0.0
        
        return {
            'avg_degree_of_separation': float(avg_path_length),
            'max_degree_of_separation': int(max_path_length),
            'fraction_connected': float(fraction_connected),
        }
    
    def compute_clustering_coefficient(self) -> Dict[str, float]:
        """
        Compute clustering coefficient and transitivity.
        
        Clustering: For each node, fraction of node's neighbors that are connected.
        Measures tendency for triads/triangles in the network.
        
        Returns:
            Dict with:
            - avg_clustering_coefficient: Average local clustering
            - global_transitivity: Global transitivity (fraction of transitive triples)
            - num_triangles: Total number of 3-cycles
        """
        # Use undirected version for clustering computation
        undirected_g = self.graph.to_undirected()
        
        # Compute clustering coefficients
        clustering = nx.clustering(undirected_g)
        avg_clustering = float(np.mean(list(clustering.values())) if clustering else 0.0)
        weighted_clustering = self._safe_float(nx.average_clustering(undirected_g, weight='weight'), default=0.0)
        
        # Compute global transitivity
        try:
            global_transitivity = nx.transitivity(undirected_g)
        except Exception:
            global_transitivity = 0.0
        
        # Count triangles
        num_triangles = sum(nx.triangles(undirected_g).values()) // 3
        
        return {
            'avg_clustering_coefficient': float(avg_clustering),
            'avg_weighted_clustering': float(weighted_clustering),
            'global_transitivity': float(global_transitivity),
            'num_triangles': int(num_triangles),
        }
    
    def compute_components(self) -> Dict[str, Any]:
        """
        Compute connected component structure.
        
        Returns:
            Dict with:
            - num_components: Total number of connected components
            - largest_component_size: Nodes in largest component
            - giant_component_ratio: Largest / total nodes
            - component_size_distribution: Histogram of sizes
        """
        # Use undirected version
        undirected_g = self.graph.to_undirected()
        components = list(nx.connected_components(undirected_g))
        
        component_sizes = sorted([len(c) for c in components], reverse=True)
        largest_size = component_sizes[0] if component_sizes else 0
        giant_ratio = largest_size / len(undirected_g.nodes()) if len(undirected_g.nodes()) > 0 else 0.0
        
        return {
            'num_components': len(components),
            'largest_component_size': int(largest_size),
            'giant_component_ratio': float(giant_ratio),
            'num_isolated_nodes': sum(1 for size in component_sizes if size == 1),
            'avg_component_size': float(np.mean(component_sizes) if component_sizes else 0.0),
            'component_size_distribution': component_sizes,
        }

    def compute_density_and_efficiency(self) -> Dict[str, float]:
        """Compute global density and efficiency metrics."""
        undirected_g = self.graph.to_undirected()
        directed_density = self._safe_float(nx.density(self.graph), default=0.0)
        undirected_density = self._safe_float(nx.density(undirected_g), default=0.0)
        global_efficiency = self._safe_float(nx.global_efficiency(undirected_g), default=0.0)

        return {
            'directed_density': float(directed_density),
            'undirected_density': float(undirected_density),
            'global_efficiency': float(global_efficiency),
        }

    def compute_centralization(self) -> Dict[str, float]:
        """Compute network centralization indicators."""
        undirected_g = self.graph.to_undirected()
        n_nodes = len(undirected_g.nodes())
        if n_nodes < 2:
            return {
                'degree_centralization': 0.0,
                'betweenness_centralization': 0.0,
            }

        degree_c = nx.degree_centrality(undirected_g)
        max_degree_c = max(degree_c.values()) if degree_c else 0.0
        # Freeman normalization for degree centralization (undirected graph).
        degree_denom = (n_nodes - 1) * (n_nodes - 2)
        degree_centralization = (
            sum(max_degree_c - v for v in degree_c.values()) / degree_denom
            if degree_denom > 0 else 0.0
        )

        between_c = nx.betweenness_centrality(undirected_g, normalized=True)
        max_between_c = max(between_c.values()) if between_c else 0.0
        between_denom = (n_nodes - 1)
        betweenness_centralization = (
            sum(max_between_c - v for v in between_c.values()) / between_denom
            if between_denom > 0 else 0.0
        )

        return {
            'degree_centralization': float(self._safe_float(degree_centralization, default=0.0)),
            'betweenness_centralization': float(self._safe_float(betweenness_centralization, default=0.0)),
        }
    
    def compute_assortativity_by_altruism(self) -> Dict[str, float]:
        """
        Compute assortativity by altruism score.
        
        Assortativity: Do high-altruism agents tend to connect with other high-altruism agents?
        Measures homophily/similarity-based network formation.
        
        Returns:
            Dict with:
            - assortativity_coefficient: Pearson correlation of neighbor altruism
            - homophily_index: 0-1 scale of tendency to connect to similar altruism
        """
        if not self.agent_altruism:
            return {
                'assortativity_coefficient': 0.0,
                'homophily_index': 0.0,
            }
        
        undirected_g = self.graph.to_undirected()

        altruism_values = {i: float(self.agent_altruism.get(i, 0.5)) for i in range(self.num_agents)}
        nx.set_node_attributes(undirected_g, altruism_values, 'altruism')

        try:
            assortativity = nx.numeric_assortativity_coefficient(undirected_g, 'altruism')
        except Exception:
            assortativity = 0.0
        assortativity = self._safe_float(assortativity, default=0.0)
        
        # Normalize assortativity to [0, 1] homophily index
        homophily_index = (assortativity + 1) / 2  # Convert [-1, 1] to [0, 1]
        homophily_index = min(1.0, max(0.0, homophily_index))

        wealth_assortativity = 0.0
        if self.agent_wealth:
            wealth_values = {i: float(self.agent_wealth.get(i, 0.0)) for i in range(self.num_agents)}
            nx.set_node_attributes(undirected_g, wealth_values, 'wealth')
            try:
                wealth_assortativity = nx.numeric_assortativity_coefficient(undirected_g, 'wealth')
            except Exception:
                wealth_assortativity = 0.0
        wealth_assortativity = self._safe_float(wealth_assortativity, default=0.0)
        
        return {
            'assortativity_coefficient': float(assortativity),
            'homophily_index': float(homophily_index),
            'wealth_assortativity_coefficient': float(wealth_assortativity),
        }
    
    def compute_all_metrics(self) -> Dict[str, Any]:
        """
        Compute all social cohesion metrics at once.
        
        Returns:
            Comprehensive dictionary of all metrics
        """
        return {
            'reciprocity': self.compute_reciprocity(),
            'degree_of_separation': self.compute_degree_of_separation(),
            'clustering': self.compute_clustering_coefficient(),
            'components': self.compute_components(),
            'density_efficiency': self.compute_density_and_efficiency(),
            'centralization': self.compute_centralization(),
            'assortativity': self.compute_assortativity_by_altruism(),
        }
    
    def __repr__(self):
        num_edges = len(self.graph.edges())
        num_nodes = len(self.graph.nodes())
        return f"InteractionGraph(nodes={num_nodes}, edges={num_edges})"


class SocialCohesionAnalyzer:
    """
    Analyze social cohesion across multiple days/episodes.
    
    Tracks how the ride-sharing network evolves and what cohesion patterns emerge.
    """
    
    def __init__(self, num_agents: int):
        """
        Initialize analyzer.
        
        Args:
            num_agents: Total number of agents
        """
        self.num_agents = num_agents
        self.daily_graphs = {}  # day -> InteractionGraph
        self.daily_metrics = {}  # day -> metrics dict
    
    def add_day_graph(self, day: int, graph: InteractionGraph):
        """Add graph for a specific day"""
        self.daily_graphs[day] = graph
        self.daily_metrics[day] = graph.compute_all_metrics()
    
    def get_aggregate_metrics(self) -> Dict[str, Any]:
        """
        Aggregate metrics across all days.
        
        Returns:
            Average and statistics of metrics across days
        """
        if not self.daily_metrics:
            return {}
        
        # Extract reciprocity across days
        reciprocities = [m['reciprocity']['reciprocity'] for m in self.daily_metrics.values()]
        
        # Extract degree of separation
        dos_values = [m['degree_of_separation']['avg_degree_of_separation'] 
                     for m in self.daily_metrics.values()]
        
        # Extract clustering
        clusterings = [m['clustering']['avg_clustering_coefficient'] 
                      for m in self.daily_metrics.values()]
        
        # Extract giant component ratios
        giant_ratios = [m['components']['giant_component_ratio'] 
                       for m in self.daily_metrics.values()]
        
        # Extract assortativity
        assorts = [m['assortativity']['assortativity_coefficient'] 
                   for m in self.daily_metrics.values()]
        
        return {
            'avg_reciprocity': float(np.mean(reciprocities)) if reciprocities else 0.0,
            'std_reciprocity': float(np.std(reciprocities)) if reciprocities else 0.0,
            'avg_degree_of_separation': float(np.mean(dos_values)) if dos_values else 0.0,
            'std_degree_of_separation': float(np.std(dos_values)) if dos_values else 0.0,
            'avg_clustering': float(np.mean(clusterings)) if clusterings else 0.0,
            'std_clustering': float(np.std(clusterings)) if clusterings else 0.0,
            'avg_giant_component_ratio': float(np.mean(giant_ratios)) if giant_ratios else 0.0,
            'avg_assortativity': float(np.mean(assorts)) if assorts else 0.0,
            'days_analyzed': len(self.daily_metrics),
        }
    
    def get_temporal_trend(self, metric_name: str) -> List[Tuple[int, float]]:
        """
        Get temporal trend of a specific metric across days.
        
        Args:
            metric_name: e.g., 'reciprocity', 'degree_of_separation'
            
        Returns:
            List of (day, value) tuples
        """
        trend = []
        for day in sorted(self.daily_metrics.keys()):
            metrics = self.daily_metrics[day]
            # Navigate nested dict
            if metric_name == 'reciprocity':
                value = metrics['reciprocity']['reciprocity']
            elif metric_name == 'degree_of_separation':
                value = metrics['degree_of_separation']['avg_degree_of_separation']
            elif metric_name == 'clustering':
                value = metrics['clustering']['avg_clustering_coefficient']
            elif metric_name == 'giant_component_ratio':
                value = metrics['components']['giant_component_ratio']
            else:
                continue
            
            trend.append((day, value))
        
        return trend
