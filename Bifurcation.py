import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

# Define the system
def g(x):
    return 1.0 / (1.0 + np.exp(80.0 * (1.0 - x)))

def f(x, r):
    return 0.2 + 0.7 * g(x) - r * x**4

def df_dx(x, r):
    gx = g(x)
    dgdx = 80.0 * gx * (1.0 - gx)
    return 0.7 * dgdx - 4.0 * r * x**3

# Root finding for each r
def roots_for_r(r, x_min=0.0, x_max=2.0, n_brackets=600):
    xs = np.linspace(x_min, x_max, n_brackets+1)
    fx = f(xs, r)
    roots = []
    for i in range(n_brackets):
        if np.isnan(fx[i]) or np.isnan(fx[i+1]):
            continue
        if fx[i] * fx[i+1] < 0:
            try:
                root = brentq(lambda x: f(x, r), xs[i], xs[i+1])
                if not any(abs(root - rr) < 1e-6 for rr in roots):
                    roots.append(root)
            except ValueError:
                pass
    return sorted(roots)

# Sweep r and collect fixed points
r_vals = np.linspace(0.05, 1.2, 400)
stable_points = []
unstable_points = []
root_counts = []

for r in r_vals:
    rs = roots_for_r(r)
    root_counts.append((r, len(rs)))
    for xstar in rs:
        slope = df_dx(xstar, r)
        if slope < 0:
            stable_points.append((r, xstar))
        else:
            unstable_points.append((r, xstar))

stable_points = np.array(stable_points)
unstable_points = np.array(unstable_points)

# Detect bifurcation points
bifurcation_labels = []
for i in range(len(root_counts) - 1):
    r1, count1 = root_counts[i]
    r2, count2 = root_counts[i+1]
    if count1 != count2:
        r_mid = (r1 + r2) / 2
        x_candidates = [x for r, x in stable_points if abs(r - r_mid) < 0.01]
        if x_candidates:
            x_avg = np.mean(x_candidates)
            bifurcation_labels.append((r_mid, x_avg))

# Plot bifurcation diagram
plt.figure(figsize=(7,5))
if len(stable_points) > 0:
    plt.plot(stable_points[:,0], stable_points[:,1], 'k-', lw=2, label='Stable fixed points')
if len(unstable_points) > 0:
    plt.plot(unstable_points[:,0], unstable_points[:,1], 'k:', lw=2, label='Unstable fixed points')

# Annotate bifurcation points
for r_bif, x_bif in bifurcation_labels:
    plt.text(r_bif, x_bif + 0.03, 'Saddle-node?', color='red', fontsize=10, ha='center')

plt.xlabel('r')
plt.ylabel('x*')
plt.title('Bifurcation diagram: fixed points x* vs r')
plt.legend
plt.show()