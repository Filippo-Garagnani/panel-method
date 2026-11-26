"""Validation 1: non-lifting flow around a circular cylinder.

Exact solution: Cp = 1 - 4 sin^2(theta).
"""

import numpy as np
from _style import plt, save, BLUE, ORANGE

from panelmethod import cylinder, PanelGeometry, solve

N = 32
x, y = cylinder(N)
sol = solve(PanelGeometry(x, y), alpha_deg=0.0, lifting=False)
theta = np.degrees(np.mod(np.arctan2(sol.yc, sol.xc), 2 * np.pi))
order = np.argsort(theta)

th = np.linspace(0, 360, 400)
cp_exact = 1 - 4 * np.sin(np.radians(th)) ** 2
err = np.abs(sol.cp - (1 - 4 * np.sin(np.radians(theta)) ** 2)).max()
print(f"cylinder, N={N}: max |Cp error| = {err:.2e}")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.plot(th, cp_exact, color=BLUE, label="Exact, $1-4\\sin^2\\theta$")
ax.plot(theta[order], sol.cp[order], "o", color=ORANGE, markersize=8,
        markeredgecolor="white", markeredgewidth=1.2, label=f"Panel method, N = {N}")
ax.set_xlabel("θ [deg]")
ax.set_ylabel("$C_p$")
ax.set_xticks(range(0, 361, 90))
ax.set_title(f"Circular cylinder: surface pressure (max error {err:.0e})")
ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.18))
save(fig, "cylinder_cp.png")
