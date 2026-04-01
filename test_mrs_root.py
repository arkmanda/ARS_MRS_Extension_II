import numpy as np
from scipy.optimize import root_scalar
import matplotlib.pyplot as plt

def solve_market_price(wealths, p_base=2.0, eta=1.5, kappa=0.05, eta_CRRA=1.5):
    # simulate the utility gap
    def utility(w):
        w = max(float(w), 1e-6)
        if eta_CRRA == 1.0:
            return np.log(w)
        else:
            return (w ** (1.0 - eta_CRRA) - 1.0) / (1.0 - eta_CRRA)
    
    def p_drive(w, price_t):
        expected_direct = 4.0 # approximate
        expected_detour = 1.0
        expected_time = expected_direct
        expected_earning = max(0.0, price_t * expected_direct - 0.5 * expected_detour)
        
        lhs = utility(w + expected_earning) - utility(w)
        rhs = (kappa * w) * expected_time
        
        utility_gap = lhs - rhs
        return 1.0 / (1.0 + np.exp(-40.0 * utility_gap))
    
    def objective(p):
        d = sum(p_drive(w, p) for w in wealths)
        d = max(d, 1.0)
        r = len(wealths) - d
        r = max(r, 0.0)
        p_target = p_base * max(1.0, (r / d) ** eta)
        return p - p_target
    
    # Bisection search
    try:
        sol = root_scalar(objective, bracket=[p_base, 50.0], method='brentq')
        p_eq = sol.root
        expected_d = sum(p_drive(w, p_eq) for w in wealths)
    except ValueError:
        # If no root, fallback to base price
        p_eq = p_base
        expected_d = sum(p_drive(w, p_eq) for w in wealths)
    return p_eq, expected_d

w = np.random.lognormal(3.0, 0.5, 100)
p, d = solve_market_price(w)
print(f"Equilibrium price: {p:.2f}, Expected drivers: {d:.1f}")

