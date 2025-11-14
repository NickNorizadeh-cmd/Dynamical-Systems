import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root, root_scalar

# Model
def f(x, r):
    return 1/5 + (7/10) / (1 + np.exp(80*(1 - x))) - r * x**4

def df_dx(x, r):
    exp_term = np.exp(80*(1 - x))
    g_prime = 80 * exp_term / (1 + exp_term)**2
    return (7/10) * g_prime - 4 * r * x**3

# Solve the saddle-node conditions: f(x, r)=0 and df_dx(x, r)=0
def saddle_node_system(vars):
    x, r = vars
    return np.array([f(x, r), df_dx(x, r)])

# Try multiple initial guesses to ensure we find the warm-to-snowball tipping
initial_guesses = [
    (0.9, 0.2), (0.95, 0.15), (1.0, 0.1), (0.85, 0.25), (0.8, 0.3),
    (1.1, 0.05), (0.7, 0.4), (0.9, 0.05)
]
solutions = []
for x0, r0 in initial_guesses:
    sol = root(saddle_node_system, x0=np.array([x0, r0]), method='hybr', tol=1e-12)
    if sol.success:
        x_sn, r_sn = sol.x
        # filter physically reasonable range
        if 0.4 < x_sn < 2.0 and 0.0 < r_sn < 1.0:
            solutions.append((x_sn, r_sn))

# De-duplicate solutions
unique = []
for x_sn, r_sn in solutions:
    if not any(np.isclose(x_sn, x2, atol=1e-6) and np.isclose(r_sn, r2, atol=1e-6) for x2, r2 in unique):
        unique.append((x_sn, r_sn))

# Select the warm-to-snowball tipping point:
# Criterion: higher-x branch vanishes as r increases past r_c (typical S-curve)
# We’ll pick the solution with x in [0.7, 1.2] and smallest r (common for the warm collapse)
candidates = [(x, r) for (x, r) in unique if 0.7 <= x <= 1.2]
if len(candidates) == 0:
    # fallback to the smallest r solution
    x_c, r_c = min(unique, key=lambda t: t[1])
else:
    x_c, r_c = min(candidates, key=lambda t: t[1])

# Print with three digits of precision as requested
print(f'[{r_c:.3f}, {x_c:.3f}]')

# Verify: small perturbations in r around r_c should change the number of equilibria by ±2
def count_roots(r, x_min=0.4, x_max=2.0, n_brackets=200):
    roots = []
    grid = np.linspace(x_min, x_max, n_brackets+1)
    for a, b in zip(grid[:-1], grid[1:]):
        fa, fb = f(a, r), f(b, r)
        if fa * fb > 0:
            continue
        try:
            sol = root_scalar(f, args=(r,), bracket=[a, b], method='brentq', xtol=1e-12, rtol=1e-10)
            if sol.converged:
                xroot = sol.root
                if not any(np.isclose(xroot, xr, atol=1e-5, rtol=0) for xr in roots):
                    roots.append(xroot)
        except ValueError:
            pass
    return sorted(roots)

roots_below = count_roots(r_c - 1e-3)
roots_above = count_roots(r_c + 1e-3)
print(f'Roots just below r_c: {len(roots_below)}, just above r_c: {len(roots_above)}')

# Build and save bifurcation diagram with the tipping point annotated
r_values = np.linspace(max(r_c - 0.1, 0.02), min(r_c + 0.2, 0.9), 400)
r_stable, x_stable = [], []
r_unstable, x_unstable = [], []

for r in r_values:
    roots = count_roots(r)
    for x in roots:
        slope = df_dx(x, r)
        if slope < 0:
            r_stable.append(r); x_stable.append(x)
        else:
            r_unstable.append(r); x_unstable.append(x)

plt.style.use('seaborn-v0_8')
fig, ax = plt.subplots(figsize=(10, 6))
# Solid for stable, dotted for unstable
ax.plot(r_stable, x_stable, color='tab:blue', linewidth=2, label='Stable')
ax.plot(r_unstable, x_unstable, color='tab:orange', linewidth=2, linestyle=':', label='Unstable')

# Annotate saddle-node tipping point
ax.scatter([r_c], [x_c], s=70, color='k', zorder=5)
ax.text(r_c + 0.01, x_c, 'Saddle-node (tipping)', fontsize=10, color='k', va='bottom', ha='left')

ax.set_xlabel('Greenhouse parameter r')
ax.set_ylabel('Equilibrium temperature x*')
ax.set_title('Bifurcation diagram with tipping point')
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig('bifurcation_x_vs_r.png', dpi=200)
plt.savefig('bifurcation_x_vs_r.pdf')
plt.show()
