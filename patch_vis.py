with open('/home/arkajit/ARS_MRS_Fixed/visualization.py', 'r') as f:
    text = f.read()

import re

# Find the end of `def create_comparison_plots` where prints happen
patch = """
    # Advanced ARS_Original Extra Metrics
    try:
        import advanced_metrics
        advanced_metrics.generate_comparison_table(ars_results_file, mrs_results_file, output_dir)
    except Exception as e:
        print(f"Failed to generate advanced metrics: {e}")

    print(f"\\n[✓] All visualization and advanced metrics generated in {output_dir}")"""

text = text.replace("    print(f\"\\n[✓] All visualizations generated in {output_dir}\")", patch)

with open('/home/arkajit/ARS_MRS_Fixed/visualization.py', 'w') as f:
    f.write(text)

