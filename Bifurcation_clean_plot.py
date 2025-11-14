import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root_scalar
from scipy.optimize import root


# Model RHS and derivative w.r.t. x
def f(x, r):
    return 1/5 + (7/10) / (1 + np.exp(80*(1 - x))) - r * x**4

def df_dx(x, r):
    # derivative of sigmoid term: (7/10) * g(x), g = 1 / (1 + e^{80(1-x)})
    # g'(x) = 80 * e^{80(1-x)} / (1 + e^{80(1-x)})^2
    exp_term = np.exp(80*(1 - x))
    g_prime = 80 * exp_term / (1 + exp_term)**2
    return (7/10) * g_prime - 4 * r * x**3

# Root finding over a tiled bracket grid
def find_roots_for_r(r, x_min=0.4, x_max=2.2, n_brackets=80):
    xs = []
    # Create overlapping brackets; ensure sign change for brentq
    grid = np.linspace(x_min, x_max, n_brackets + 1)
    for a, b in zip(grid[:-1], grid[1:]):
        fa, fb = f(a, r), f(b, r)
        if np.isnan(fa) or np.isnan(fb):
            continue
        if fa == 0:  # capture exact hits
            root = a
        elif fb == 0:
            root = b
        elif fa * fb > 0:
            continue
        else:
            try:
                sol = root_scalar(f, args=(r,), bracket=[a, b], method='brentq', xtol=1e-12, rtol=1e-10, maxiter=200)
                if sol.converged:
                    root = sol.root
                else:
                    continue
            except ValueError:
                continue
        # de-duplicate
        if not any(np.isclose(root, x0, atol=1e-4, rtol=0) for x0 in xs):
            xs.append(root)
    # sort roots
    return sorted(xs)

# Sweep r and collect equilibria with stability
r_values = np.linspace(0.05, 0.8, 200)
r_stable, x_stable = [], []
r_unstable, x_unstable = [], []

for r in r_values:
    roots = find_roots_for_r(r)
    for x in roots:
        slope = df_dx(x, r)
        if slope < 0:
            r_stable.append(r); x_stable.append(x)
        else:
            r_unstable.append(r); x_unstable.append(x)

from scipy.optimize import root

def saddle_node_system(vars):
    x, r = vars
    return [f(x, r), df_dx(x, r)]

# Try different initial guesses to find both bifurcations
guesses = [(0.9, 0.2), (1.1, 0.05), (0.7, 0.4)]
bif_points = []
for g in guesses:
    sol = root(saddle_node_system, g, method='hybr')
    if sol.success:
        x_c, r_c = sol.x
        if 0.4 < x_c < 2.0 and 0.0 < r_c < 1.0:
            bif_points.append((r_c, x_c))


for r_c, x_c in bif_points:
    print(f"[{r_c:.3f}, {x_c:.3f}]")

# Plot stable/unstable branches as before
plt.figure(figsize=(10,6))
plt.plot(r_stable, x_stable, 'b-', label='Stable equilibria')
plt.plot(r_unstable, x_unstable, 'orange', linestyle=':', label='Unstable equilibria')

# Mark and label bifurcation points
for r_c, x_c in bif_points:
    plt.scatter([r_c], [x_c], c='k', s=70, zorder=5)
    plt.text(r_c+0.01, x_c, 'Saddle-node bifurcation', fontsize=9, color='k')

plt.xlabel('Greenhouse parameter r')
plt.ylabel('Equilibrium temperature x*')
plt.title('Bifurcation diagram with labeled saddle-node bifurcations')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('bifurcation.png', dpi=200)
plt.savefig('bifurcation.pdf')
plt.show()
