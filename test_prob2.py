import numpy as np

def utility(w, eta_CRRA=1.5):
    w = max(float(w), 1e-6)
    if eta_CRRA == 1.0: return np.log(w)
    return (w ** (1.0 - eta_CRRA) - 1.0) / (1.0 - eta_CRRA)

def p_drive(w, price_t, kappa=0.001):
    expected_direct = 4.0
    expected_detour = 1.0
    expected_earning = max(0.0, price_t * expected_direct - 0.15 * expected_detour)
    lhs = utility(w + expected_earning) - utility(w)
    rhs = (kappa * w) * expected_direct
    utility_gap = lhs - rhs
    return 1.0 / (1.0 + np.exp(-40.0 * utility_gap))

for w in [1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 500.0]:
    print(f"w={w:5.1f}: p_drive={p_drive(w, 1.0):.4f}")

