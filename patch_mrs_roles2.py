import re

with open("env/env.py", "r") as f:
    text = f.read()

# Replace decide_agent_roles_mrs
def repl_roles(m):
    return '''    def decide_agent_roles_mrs(self):
        """Daily role assignment for MRS with endogenous price and equilibrium bounding."""
        active_agents = [agent for agent in self.agents if agent not in self.never_joined_agents and self.agent_role.get(agent) != 'dropout']
        if not active_agents:
            return

        total_active = len(active_agents)
        
        # Calculate ENDOGENOUS PRICE based on PREVIOUS DAY
        n_drivers_prev = len([a for a in active_agents if self.agent_role.get(a) == 'driver'])
        n_riders_prev = max(1, total_active - n_drivers_prev)
        n_drivers_prev = max(1, n_drivers_prev)
        # Endogenous market clearing price
        price_t = self._mrs_market_price(n_drivers_prev, n_riders_prev)

        # Probabilistic assignment
        initial_assignments = {}
        for agent in active_agents:
            p_drive = self._mrs_drive_probability(self.mrs_wealth.get(agent, 1.0), price_t)
            initial_assignments[agent] = 'driver' if random.random() < p_drive else 'rider'

        initial_drivers = [a for a, r in initial_assignments.items() if r == 'driver']
        initial_riders = [a for a, r in initial_assignments.items() if r == 'rider']

        # Enforce equilibrium constraint [L, H] -> e.g. approx [0.44N, 0.55N]
        min_drivers = int(0.44 * total_active)
        max_drivers = int(0.55 * total_active)

        drivers_by_wealth = sorted(initial_drivers, key=lambda x: self.mrs_wealth.get(x, 1.0), reverse=True) # Wealthiest drivers
        riders_by_wealth = sorted(initial_riders, key=lambda x: self.mrs_wealth.get(x, 1.0)) # Poorest riders

        if len(initial_drivers) > max_drivers:
            excess = len(initial_drivers) - max_drivers
            for i in range(excess):
                if i < len(drivers_by_wealth):
                    initial_assignments[drivers_by_wealth[i]] = 'rider'
        elif len(initial_drivers) < min_drivers:
            shortfall = min_drivers - len(initial_drivers)
            for i in range(shortfall):
                if i < len(riders_by_wealth):
                    initial_assignments[riders_by_wealth[i]] = 'driver'

        for agent, role in initial_assignments.items():
            self.agent_role[agent] = role
'''

text = re.sub(r'    def decide_agent_roles_mrs\(self\):.*?(?=    def get_dropout_statistics)', repl_roles, text, flags=re.DOTALL)

with open("env/env.py", "w") as f:
    f.write(text)
print("Patched Day > 1")
