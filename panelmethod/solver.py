"""Hess-Smith panel method for 2D incompressible potential flow.

Each panel carries a constant-strength source sigma_j; all panels share
one constant vortex strength gamma. The N + 1 unknowns are found from

* flow tangency (zero normal velocity) at the N panel mid-points, and
* the Kutta condition: equal tangential speed on the two panels
  adjacent to the trailing edge.

Nodes must be ordered counter-clockwise starting at the TE
(see :mod:`panelmethod.geometry`). Free stream speed is 1.

Reference: J. Katz & A. Plotkin, *Low-Speed Aerodynamics*, 2nd ed.,
Cambridge University Press, 2001, ch. 11.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Solution:
    alpha_deg: float
    xc: np.ndarray      # control point x
    yc: np.ndarray      # control point y
    vt: np.ndarray      # tangential surface velocity
    cp: np.ndarray      # pressure coefficient at control points
    sigma: np.ndarray   # source strengths
    gamma: float        # vortex strength (CCW positive)
    cl: float           # lift coefficient (pressure integration)
    cd: float           # pressure drag coefficient (~0 in potential flow)
    cm: float           # pitching moment about x = 0.25 (nose-up positive)
    cl_kj: float        # lift from Kutta-Joukowski, -2*Gamma/(V c)


class PanelGeometry:
    """Panel geometry and the influence matrices (independent of alpha)."""

    def __init__(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        self.x, self.y = x, y
        dx, dy = np.diff(x), np.diff(y)
        self.length = np.hypot(dx, dy)
        self.tx, self.ty = dx / self.length, dy / self.length
        # outward normal for counter-clockwise ordering
        self.nx, self.ny = self.ty, -self.tx
        self.xc = 0.5 * (x[:-1] + x[1:])
        self.yc = 0.5 * (y[:-1] + y[1:])
        self.chord = x.max() - x.min()
        self.n = len(self.length)
        self._influence()

    def _influence(self):
        """Velocities induced at every control point by unit singularities.

        Computed in each panel's local frame (x' along the panel, y' to its
        left, i.e. towards the inside of the body) and rotated back to the
        global frame.
        """
        xi, yi = self.xc[:, None], self.yc[:, None]
        tx, ty = self.tx[None, :], self.ty[None, :]
        # point coordinates in the local frame of panel j
        rx, ry = xi - self.x[None, :-1], yi - self.y[None, :-1]
        xl = rx * tx + ry * ty
        yl = -rx * ty + ry * tx
        L = self.length[None, :]

        r1 = np.hypot(xl, yl)
        r2 = np.hypot(xl - L, yl)
        log_term = np.log(r1 / r2) / (2 * np.pi)
        dtheta = np.arctan2(yl, xl - L) - np.arctan2(yl, xl)
        # self-influence: evaluate on the outer (flow) side of the panel
        np.fill_diagonal(dtheta, -np.pi)
        ang_term = dtheta / (2 * np.pi)

        # unit source: u' = ln(r1/r2)/2pi, v' = dtheta/2pi
        us_l, vs_l = log_term, ang_term
        # unit CCW vortex: u' = -dtheta/2pi, v' = ln(r1/r2)/2pi
        uv_l, vv_l = -ang_term, log_term

        def to_global(ul, vl):
            return ul * tx - vl * ty, ul * ty + vl * tx

        us, vs = to_global(us_l, vs_l)
        uv, vv = to_global(uv_l, vv_l)

        ni = (self.nx[:, None], self.ny[:, None])
        ti = (self.tx[:, None], self.ty[:, None])
        self.As_n = us * ni[0] + vs * ni[1]
        self.As_t = us * ti[0] + vs * ti[1]
        self.Av_n = (uv * ni[0] + vv * ni[1]).sum(axis=1)
        self.Av_t = (uv * ti[0] + vv * ti[1]).sum(axis=1)


def solve(geom: PanelGeometry, alpha_deg: float, lifting: bool = True,
          x_ref: float = 0.25) -> Solution:
    """Solve the flow around ``geom`` at angle of attack ``alpha_deg``.

    Set ``lifting=False`` for bodies without a sharp trailing edge (e.g. a
    cylinder): only sources are used and no Kutta condition is applied.
    """
    a = np.radians(alpha_deg)
    vinf = np.array([np.cos(a), np.sin(a)])
    n = geom.n
    rhs_n = -(vinf[0] * geom.nx + vinf[1] * geom.ny)

    if lifting:
        A = np.zeros((n + 1, n + 1))
        b = np.zeros(n + 1)
        A[:n, :n] = geom.As_n
        A[:n, n] = geom.Av_n
        b[:n] = rhs_n
        # Kutta condition: vt_first + vt_last = 0
        A[n, :n] = geom.As_t[0] + geom.As_t[-1]
        A[n, n] = geom.Av_t[0] + geom.Av_t[-1]
        b[n] = -(vinf @ [geom.tx[0], geom.ty[0]] + vinf @ [geom.tx[-1], geom.ty[-1]])
        sol = np.linalg.solve(A, b)
        sigma, gamma = sol[:n], sol[n]
    else:
        sigma = np.linalg.solve(geom.As_n, rhs_n)
        gamma = 0.0

    vt = geom.As_t @ sigma + gamma * geom.Av_t + vinf[0] * geom.tx + vinf[1] * geom.ty
    cp = 1.0 - vt**2

    # forces: dF = -cp * n * ds (per unit dynamic pressure)
    fx = -np.sum(cp * geom.nx * geom.length) / geom.chord
    fy = -np.sum(cp * geom.ny * geom.length) / geom.chord
    cl = fy * np.cos(a) - fx * np.sin(a)
    cd = fx * np.cos(a) + fy * np.sin(a)
    # moment about (x_ref, 0), nose-up positive
    mz = np.sum(cp * geom.length * ((geom.xc - x_ref) * geom.ny - geom.yc * geom.nx))
    cm = mz / geom.chord**2

    circulation = gamma * geom.length.sum()
    cl_kj = -2.0 * circulation / geom.chord

    return Solution(alpha_deg, geom.xc, geom.yc, vt, cp, sigma, gamma,
                    cl, cd, cm, cl_kj)


def polar(geom: PanelGeometry, alphas_deg):
    """Run a sweep in angle of attack; returns arrays (alpha, cl, cm)."""
    sols = [solve(geom, a) for a in alphas_deg]
    return (np.asarray(alphas_deg, float),
            np.array([s.cl for s in sols]),
            np.array([s.cm for s in sols]))
