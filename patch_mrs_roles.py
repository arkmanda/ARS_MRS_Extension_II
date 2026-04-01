import re

with open("env/env.py", "r") as f:
    text = f.read()

# Replace decide_agent_roles_day1_mrs
def repl_day1(m):
    return '''    def decide_agent_roles_day1_mrs(self):
        """Day-1 role assignment for MRS with equilibrium constraint enforced."""
        active_agents = [agent for agent in self.agents if agent not in self.never_joined_agents]
        if not active_agents:
            return

        total_active = len(active_agents)
        target_drivers = total_active // 2
        target_riders = total_active - target_drivers
        
        # Calculate base probabilities
        price_t = self._mrs_market_price(target_drivers, target_riders)
        
        initial_assignments = {}
        for agent in active_agents:
            p_drive = self._mrs_drive_probability(self.mrs_wealth.get(agent, 1.0), price_t)
            initial_assignments[agent] = 'driver' if random.random() < p_drive else 'rider'

        initial_drivers = [a for a, r in initial_assignments.items() if r == 'driver']
        initial_riders = [a for a, r in initial_assignments.items() if r == 'rider']

        # Enforce equilibrium constraint (1:1 ratio) like ARS
        drivers_by_wealth = sorted(initial_drivers, key=lambda x: self.mrs_wealth.get(x, 1.0), reverse=True) # Wealthiest drivers
        riders_by_wealth = sorted(initial_riders, key=lambda x: self.mrs_wealth.get(x, 1.0)) # Poorest riders

        if len(initial_drivers) > target_drivers:
            excess = len(initial_drivers) - target_drivers
            for i in range(excess):
                if i < len(drivers_by_wealth):
                    initial_assignments[drivers_by_wealth[i]] = 'rider'
        elif len(initial_riders) > target_riders:
            excess = len(initial_riders) - target_riders
            for i in range(excess):
                if i < len(riders_by_wealth):
                    initial_assignments[riders_by_wealth[i]] = 'driver'

        for agent, role in initial_assignments.items():
            self.agent_role[agent] = role

        for agent in self.never_joined_agents:
            self.agent_role[agent] = 'never_joined'
'''

text = re.sub(r'    def decide_agent_roles_day1_mrs\(self\):.*?        for agent in self\.never_joined_agents:\n            self\.agent_role\[agent\] = \'never_joined\'', repl_day1, text, flags=re.DOTALL)

with open("env/env.py", "w") as f:
    f.write(text)
print("Patched Day 1")
