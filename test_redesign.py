import re

# We will apply:
# 1. decided_agent_roles_day1_mrs: enforce 1:1 ratio by sorting by wealth and swapping.
# 2. decide_agent_roles_mrs: calculate price using YESTERDAY's roles!
#    Then assign probabilistically. Then enforce [L,H] band bounds, e.g. 45% to 55% drivers,
#    or just fallback to 50/50 exactly if it drifts too far.

