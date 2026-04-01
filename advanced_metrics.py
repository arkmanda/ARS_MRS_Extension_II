import numpy as np
import json
import os
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Any

def calculate_reintegration_score(env_data: Dict[str, Any]) -> Dict[str, float]:
    dropouts = env_data.get("agent_dropout_events", {})
    reints = env_data.get("reintegration_events", [])
    total_dropouts = sum(len(events) for events in dropouts.values()) if isinstance(dropouts, dict) else sum(len(x) for x in dropouts) if isinstance(dropouts, list) else 0
    total_returns = len(reints)
    
    if total_dropouts == 0:
        return { "final_reintegration_score": 100.0 if total_returns > 0 else 0.0, "basic_rate": 0, "quick_return_rate": 0, "stability_score": 0, "total_dropouts": 0, "total_returns": 0 }
        
    basic_rate = total_returns / total_dropouts
    quick_returns = 0
    time_weighted_sum = 0.0
    
    for event in reints:
        if len(event) >= 3:
            days_out = event[2] - event[1]
            time_weighted_sum += np.exp(-0.2 * days_out)
            if days_out <= 2:
                quick_returns += 1
                
    time_weighted_rate = time_weighted_sum / total_returns if total_returns > 0 else 0
    quick_return_rate = quick_returns / total_dropouts
    
    stable_returns = 0
    for event in reints:
        agent_id = str(event[0])
        if isinstance(dropouts, dict) and agent_id in dropouts:
            if max(dropouts[agent_id]) < event[2]:
                stable_returns += 1
    stability_score = stable_returns / total_dropouts if total_dropouts else 0
    
    final_score = (basic_rate * 0.2 + time_weighted_rate * 0.3 + quick_return_rate * 0.25 + stability_score * 0.25) * 100
    return {
        "final_reintegration_score": final_score,
        "basic_rate": basic_rate,
        "quick_return_rate": quick_return_rate,
        "stability_score": stability_score,
        "total_dropouts": total_dropouts,
        "total_returns": total_returns
    }

def calculate_benefits_and_inequality(results_dict: Dict) -> Dict:
    dist_benefits = []
    
    ep_metrics = results_dict.get("episode_metrics", {})
    agent_dist_sharing = ep_metrics.get("agent_dist_sharing", [])
    agent_dist_no_sharing = ep_metrics.get("agent_dist_no_sharing", [])
    
    if agent_dist_sharing and agent_dist_no_sharing:
        last_share = agent_dist_sharing[-1]
        last_no = agent_dist_no_sharing[-1]
        for agent, dist_share in last_share.items():
            if str(agent) in last_no or agent in last_no:
                dist_no = last_no.get(str(agent), last_no.get(agent))
                if dist_no is not None:
                    dist_benefits.append(dist_no - dist_share)
                
    d_benefits = np.array(dist_benefits) if dist_benefits else np.array([0])
    avg_benefit = np.mean(d_benefits)
    
    if len(d_benefits) > 0:
        sorted_b = np.sort(d_benefits - np.min(d_benefits))
        n = len(sorted_b)
        cum_b = np.cumsum(sorted_b)
        gini = (n + 1 - 2 * np.sum(cum_b) / cum_b[-1]) / n if cum_b[-1] > 0 else 0
    else:
        gini = 0.0
        
    winners = np.sum(d_benefits > 0)
    losers = np.sum(d_benefits < 0)
    
    return {
        "avg_distance_benefit": float(avg_benefit),
        "gini_coefficient": float(gini),
        "winners": int(winners),
        "losers": int(losers),
        "total_agents_analyzed": len(d_benefits),
        "benefits_array": d_benefits.tolist()
    }

def plot_lorenz_curve(benefits_ars, benefits_mrs, output_dir):
    plt.figure(figsize=(8, 6))
    
    def add_lorenz(arr, label, color):
        if len(arr) == 0: return
        sorted_b = np.sort(arr - np.min(arr))
        n = len(sorted_b)
        cum_b = np.cumsum(sorted_b)
        if cum_b[-1] == 0: return
        x = np.linspace(0, 1, n+1)
        y = np.append([0], cum_b / cum_b[-1])
        plt.plot(x, y, label=label, linewidth=2, color=color)
        
    add_lorenz(np.array(benefits_ars), "ARS Distance Benefits", "blue")
    add_lorenz(np.array(benefits_mrs), "MRS Distance Benefits", "red")
    
    plt.plot([0, 1], [0, 1], 'k--', label="Line of Equality")
    plt.title("Lorenz Curve of Agent Benefits (Distance Saved)")
    plt.xlabel("Cumulative Share of Agents (Poorest to Richest)")
    plt.ylabel("Cumulative Share of Benefits")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(output_dir, "lorenz_curve_comparison.png"), dpi=300)
    plt.close()

def plot_reintegration_comparison(ars_reint, mrs_reint, output_dir):
    labels = ['Reintegration Score', 'Basic Rate', 'Quick Return Rate', 'Stability Score']
    
    scale_factor = 100.0  # display rates as % alongside the overall score
    ars_vals = [
        ars_reint["final_reintegration_score"],
        ars_reint["basic_rate"] * scale_factor,
        ars_reint["quick_return_rate"] * scale_factor,
        ars_reint["stability_score"] * scale_factor
    ]
    mrs_vals = [
        mrs_reint["final_reintegration_score"],
        mrs_reint["basic_rate"] * scale_factor,
        mrs_reint["quick_return_rate"] * scale_factor,
        mrs_reint["stability_score"] * scale_factor
    ]
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, ars_vals, width, label='ARS', color='blue', alpha=0.7)
    ax.bar(x + width/2, mrs_vals, width, label='MRS', color='red', alpha=0.7)
    
    ax.set_ylabel('Score / Percentage (%)')
    ax.set_title('Reintegration & Stability Metrics Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    
    plt.grid(axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "reintegration_metrics_comparison.png"), dpi=300)
    plt.close()

def generate_comparison_table(ars_results_file: str, mrs_results_file: str, output_dir: str):
    import pandas as pd
    
    try:
        with open(ars_results_file, 'r') as f:
            ars_res = json.load(f)
    except:
        ars_res = {}
        
    try:
        with open(mrs_results_file, 'r') as f:
            mrs_res = json.load(f)
    except:
        mrs_res = {}
        
    table_data = []
    ars_b = []
    mrs_b = []
    ars_r = {}
    mrs_r = {}
    
    for name, res in [("ARS", ars_res), ("MRS", mrs_res)]:
        if not res:
            continue
        reint = calculate_reintegration_score(res.get("env_tracking", {}))
        benefits = calculate_benefits_and_inequality(res)
            
        if name == "ARS":
            ars_b = benefits["benefits_array"]
            ars_r = reint
        else:
            mrs_b = benefits["benefits_array"]
            mrs_r = reint

        table_data.append({
            "Model": name,
            "Reint. Score (%)": round(reint["final_reintegration_score"], 2),
            "Dropouts": reint["total_dropouts"],
            "Returns": reint["total_returns"],
            "Avg Dist Benefit": round(benefits["avg_distance_benefit"], 2),
            "Gini Coef": round(benefits["gini_coefficient"], 4),
            "Winners": benefits["winners"],
            "Losers": benefits["losers"]
        })

    if table_data:
        df = pd.DataFrame(table_data)
        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, "advanced_metrics_comparison.csv")
        df.to_csv(csv_path, index=False)
        print(f"\\n========= ADVANCED METRICS COMPARISON =========")
        print(df.to_string(index=False))
        print(f"===============================================\n")
        print(f"[✓] Advanced Metrics Table saved to {csv_path}")
        
        # Plot generated graphs
        if len(ars_b) > 0 or len(mrs_b) > 0:
            plot_lorenz_curve(ars_b, mrs_b, output_dir)
            print(f"[✓] Lorenz Curve plotted")
            
        if ars_r or mrs_r:
            plot_reintegration_comparison(ars_r, mrs_r, output_dir)
            print(f"[✓] Reintegration Metrics plotted")
        
        return csv_path
    else:
        print("[!] Could not generate table: results not available.")
        return None

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ars-results", type=str, default="results/paper_scale_cpu/simulation_results_ars.json")
    parser.add_argument("--mrs-results", type=str, default="results/paper_scale_cpu/simulation_results_mrs.json")
    parser.add_argument("--output-dir", type=str, default="results/paper_scale_cpu/plots")
    args = parser.parse_args()
    
    generate_comparison_table(args.ars_results, args.mrs_results, args.output_dir)
