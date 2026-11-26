"""Validation 2: lifting flow around a Kármán-Trefftz airfoil.

The conformal map gives the exact potential-flow solution, so both the
pressure distribution and the lift coefficient can be checked, and the
order of convergence of the method measured.
"""

import numpy as np
from _style import plt, save, BLUE, ORANGE, AQUA, INK2

from panelmethod import KarmanTrefftzAirfoil, PanelGeometry, solve

ALPHA = 5.0
foil = KarmanTrefftzAirfoil(thickness=0.1, camber=0.05, te_angle_deg=10.0)
cl_exact = foil.exact_cl(ALPHA)

# --- pressure distribution ---------------------------------------------
N = 80
x, y = foil.nodes(N)
sol = solve(PanelGeometry(x, y), ALPHA)
xe, ye, cpe = foil.exact_cp(ALPHA)

fig, (ax, axg) = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1]})
ax.plot(xe, cpe, color=BLUE, label="Exact (conformal map)")
ax.plot(sol.xc, sol.cp, "o", color=ORANGE, markersize=8, markeredgecolor="white",
        markeredgewidth=1.2, label=f"Panel method, N = {N}")
ax.invert_yaxis()
ax.set_ylabel("$C_p$")
ax.set_title(f"Kármán–Trefftz airfoil, α = {ALPHA:g}°: surface pressure")
ax.legend(loc="lower right")
axg.fill(x, y, color="#e7e7e7", edgecolor=INK2, linewidth=1)
axg.set_aspect("equal")
axg.set_xlabel("x / c")
axg.grid(False)
axg.set_yticks([])
axg.spines["left"].set_visible(False)
save(fig, "karman_trefftz_cp.png")

# --- convergence study ----------------------------------------------------
Ns = np.array([25, 50, 100, 200, 400, 800, 1600])
err_p, err_kj = [], []
for n in Ns:
    s = solve(PanelGeometry(*foil.nodes(n)), ALPHA)
    err_p.append(abs(s.cl - cl_exact) / cl_exact)
    err_kj.append(abs(s.cl_kj - cl_exact) / cl_exact)
err_p, err_kj = np.array(err_p), np.array(err_kj)
order_p = -np.polyfit(np.log(Ns[2:]), np.log(err_p[2:]), 1)[0]
order_kj = -np.polyfit(np.log(Ns[2:]), np.log(err_kj[2:]), 1)[0]

print(f"exact Cl = {cl_exact:.5f}")
print(" N     Cl error (pressure)   Cl error (Kutta-Joukowski)")
for n, a, b in zip(Ns, err_p, err_kj):
    print(f"{n:5d}   {100*a:8.3f} %            {100*b:8.3f} %")
print(f"observed order: pressure {order_p:.2f}, Kutta-Joukowski {order_kj:.2f}")

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.loglog(Ns, 100 * err_p, "o-", color=BLUE, markersize=8, markeredgecolor="white",
          markeredgewidth=1.2, label=f"Pressure integration (order {order_p:.1f})")
ax.loglog(Ns, 100 * err_kj, "s-", color=AQUA, markersize=8, markeredgecolor="white",
          markeredgewidth=1.2, label=f"Kutta–Joukowski, $-2\\Gamma/V_\\infty c$ (order {order_kj:.1f})")
ref = 100 * err_p[2] * Ns[2] / Ns
ax.loglog(Ns, ref, "--", color=INK2, linewidth=1, label="slope −1")
ax.set_xlabel("Number of panels N")
ax.set_ylabel("Relative error in $C_l$ [%]")
ax.set_title(f"Grid convergence of $C_l$ (exact $C_l$ = {cl_exact:.4f})")
ax.legend(loc="lower left")
ax.grid(True, which="minor", color="#f1f1f1", linewidth=0.5)
save(fig, "convergence.png")
