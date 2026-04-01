with open('/home/arkajit/ARS_MRS_Fixed/simulation.py', 'r') as f:
    text = f.read()

import re

# Add empty lists for mapping
text = text.replace("        per_agent_sharing = []\n        per_agent_no_sharing = []", "        per_agent_sharing = []\n        per_agent_no_sharing = []\n        agent_dist_sharing = {}\n        agent_dist_no_sharing = {}")

# Inside loop, record agent dist
text = text.replace("            per_agent_sharing.append(shared_distance)\n            per_agent_no_sharing.append(direct_distance)", "            per_agent_sharing.append(shared_distance)\n            per_agent_no_sharing.append(direct_distance)\n            agent_dist_sharing[agent] = shared_distance\n            agent_dist_no_sharing[agent] = direct_distance")

text = text.replace("            \"avg_per_agent_distance_sharing\": float(np.mean(per_agent_sharing)) if per_agent_sharing else 0.0,", "            \"avg_per_agent_distance_sharing\": float(np.mean(per_agent_sharing)) if per_agent_sharing else 0.0,\n            \"agent_dist_sharing\": agent_dist_sharing,\n            \"agent_dist_no_sharing\": agent_dist_no_sharing,")

with open('/home/arkajit/ARS_MRS_Fixed/simulation.py', 'w') as f:
    f.write(text)
