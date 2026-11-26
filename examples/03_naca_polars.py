"""NACA 4-digit airfoils: lift curves, pressure distributions and the
effect of thickness and camber, compared with thin airfoil theory."""

import numpy as np
from _style import plt, save, BLUE, ORANGE, AQUA, INK2

from panelmethod import naca4, PanelGeometry, solve, polar, thin_airfoil

N = 200
alphas = np.arange(-4, 12.1, 1.0)
foils = [("0012", BLUE), ("2412", ORANGE), ("4412", AQUA)]

# --- lift curves ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4.4))
print("airfoil  dCl/da [1/rad]  alpha_L0 panel  alpha_L0 TAT  Cm_c/4 panel  Cm_c/4 TAT")
for code, color in foils:
    g = PanelGeometry(*naca4(code, N))
    a, cl, cm = polar(g, alphas)
    slope, icpt = np.polyfit(np.radians(a), cl, 1)
    a0 = -np.degrees(icpt / slope)
    print(f"NACA {code}   {slope:8.3f}       {a0:8.3f}       "
          f"{thin_airfoil.zero_lift_angle(code):8.3f}     {cm.mean():8.4f}   "
          f"{thin_airfoil.cm_quarter_chord(code):8.4f}")
    ax.plot(a, cl, "o-", color=color, markersize=8, markeredgecolor="white",
            markeredgewidth=1.2)
    ax.plot(alphas, thin_airfoil.cl(code, alphas), "--", color=color, linewidth=1.2)
    ax.annotate(f"NACA {code}", (a[-1], cl[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", color=INK2)
ax.set_xlabel("α [deg]")
ax.set_ylabel("$C_l$")
ax.set_xlim(alphas[0] - 0.5, alphas[-1] + 3)
ax.set_title("Lift curves: panel method vs thin airfoil theory")
ax.plot([], [], "o-", color=INK2, markersize=8, markeredgecolor="white",
        label="Panel method (N = 200)")
ax.plot([], [], "--", color=INK2, linewidth=1.2, label="Thin airfoil theory")
ax.legend(loc="upper left")
save(fig, "naca_lift_curves.png")

# --- pressure distributions for NACA 2412 ----------------------------------
g = PanelGeometry(*naca4("2412", N))
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for alpha, color in [(0, BLUE), (4, ORANGE), (8, AQUA)]:
    s = solve(g, alpha)
    ax.plot(s.xc, s.cp, color=color, label=f"α = {alpha}°, $C_l$ = {s.cl:.3f}")
ax.invert_yaxis()
ax.set_xlabel("x / c")
ax.set_ylabel("$C_p$")
ax.set_title("NACA 2412: surface pressure distribution")
ax.legend(loc="upper right")
save(fig, "naca2412_cp.png")

# --- geometry -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 2.2))
for code, color in foils:
    x, y = naca4(code, N)
    ax.plot(x, y, color=color, label=f"NACA {code}")
ax.set_aspect("equal")
ax.set_xlabel("x / c")
ax.set_title("Airfoils (cosine spacing, closed trailing edge)")
ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.62))
save(fig, "naca_geometry.png")
