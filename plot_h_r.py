import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Parameter ranges
r = np.linspace(-4, 4, 801)
h = np.linspace(-5, 5, 801)
R, H = np.meshgrid(r, h)

# Discriminant
Delta = R**2 + 4*H

# Regions
region_two = Delta > 0       # two real fixed points
region_one = (np.abs(Delta) < 0.05)  # widened band for double root
region_none = Delta < 0      # no real fixed points

# Color map for regions: [no fixed points, two fixed points, double fixed point]
cmap = mcolors.ListedColormap(["#f4d7d7", "#d7f4d7", "#c19a6b"])  # brown for double root
region = np.zeros_like(Delta, dtype=int)
region[region_two] = 1
region[region_one] = 2

# Plot
fig, ax = plt.subplots(figsize=(7,6), dpi=150)
im = ax.imshow(region, origin='lower',
               extent=[r.min(), r.max(), h.min(), h.max()],
               cmap=cmap, alpha=0.7, interpolation='nearest')

# Saddle-node bifurcation curve (true parabola)
h_curve = -0.25 * r**2
ax.plot(r, h_curve, 'k-', lw=2.5, label=r'$h=-r^2/4$ (saddle-node curve)')
ax.plot(r, h_curve, color='#c19a6b', lw=2.5, ls='--', label='Double fixed point curve')

# h=0 slice and transcritical point
ax.axhline(0, color='gray', lw=1.5, ls='--', label=r'$h=0$ slice')
ax.plot(0, 0, 'ko', ms=6, label='Transcritical at $(h,r)=(0,0)$')

# Region labels
ax.text(3.0, 2.5, 'Two fixed points\n(upper stable, lower unstable)',
        ha='center', va='center', fontsize=10)
ax.text(0.0, -3.5, 'No fixed points',
        ha='center', va='center', fontsize=10)
ax.text(-3.2, -2.5, 'Double fixed point\n(non-hyperbolic)',
        ha='center', va='center', fontsize=10,
        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))

# Formatting
ax.set_xlabel(r'$r$')
ax.set_ylabel(r'$h$')
ax.set_title('(h, r) plane with bifurcation curve and stability regions')
ax.legend(loc='upper right', framealpha=0.95)

# Force equal aspect ratio so parabola looks correct
ax.set_aspect('equal', adjustable='box')

# Colorbar legend
cbar = plt.colorbar(im, ax=ax, ticks=[0,1,2])
cbar.ax.set_yticklabels(['No fixed points', 'Two fixed points', 'Double fixed point'])

plt.tight_layout()
plt.savefig('bifurcation_hr_plane.png', dpi=300)   # change to .pdf if desired
plt.show()
