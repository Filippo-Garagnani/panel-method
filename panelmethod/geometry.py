"""Airfoil and body geometry generators.

All closed contours are returned as arrays of nodes ordered
counter-clockwise, starting and ending at the trailing edge
(TE -> upper surface -> LE -> lower surface -> TE), the same
convention used by XFOIL. The first and last node coincide.
"""

import numpy as np


def naca4(code: str, n_panels: int = 160, closed_te: bool = True):
    """NACA 4-digit airfoil with cosine spacing.

    Parameters
    ----------
    code : str
        Four-digit designation, e.g. "2412".
    n_panels : int
        Total number of panels (must be even).
    closed_te : bool
        If True, use the modified thickness coefficient (-0.1036) so the
        trailing edge closes exactly.

    Returns
    -------
    x, y : ndarray, shape (n_panels + 1,)
        Node coordinates, chord normalised to 1.
    """
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"invalid NACA 4-digit code: {code!r}")
    if n_panels % 2:
        raise ValueError("n_panels must be even")

    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0
    t = int(code[2:]) / 100.0

    n_half = n_panels // 2
    beta = np.linspace(0.0, np.pi, n_half + 1)
    xc = 0.5 * (1.0 - np.cos(beta))  # cosine spacing, LE -> TE

    a4 = -0.1036 if closed_te else -0.1015
    yt = 5 * t * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2
                  + 0.2843 * xc**3 + a4 * xc**4)

    yc = np.zeros_like(xc)
    dyc = np.zeros_like(xc)
    if m > 0 and p > 0:
        fwd = xc < p
        yc[fwd] = m / p**2 * (2 * p * xc[fwd] - xc[fwd] ** 2)
        dyc[fwd] = 2 * m / p**2 * (p - xc[fwd])
        aft = ~fwd
        yc[aft] = m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * xc[aft] - xc[aft] ** 2)
        dyc[aft] = 2 * m / (1 - p) ** 2 * (p - xc[aft])
    th = np.arctan(dyc)

    xu, yu = xc - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = xc + yt * np.sin(th), yc - yt * np.cos(th)

    # TE -> upper -> LE -> lower -> TE
    x = np.concatenate([xu[::-1], xl[1:]])
    y = np.concatenate([yu[::-1], yl[1:]])
    if closed_te:
        y[0] = y[-1] = yc[-1]
    return x, y


def cylinder(n_panels: int = 64, radius: float = 1.0):
    """Circular cylinder, nodes counter-clockwise starting at (R, 0)."""
    theta = np.linspace(0.0, 2 * np.pi, n_panels + 1)
    # rotate by half a panel so no node sits exactly on a stagnation point
    theta = theta - np.pi / n_panels
    x, y = radius * np.cos(theta), radius * np.sin(theta)
    x[-1], y[-1] = x[0], y[0]
    return x, y


class KarmanTrefftzAirfoil:
    """Kármán-Trefftz airfoil with its exact potential-flow solution.

    A circle of radius R centred at mu in the zeta-plane, passing through
    zeta = b, is mapped by

        (z - n b) / (z + n b) = ((zeta - b) / (zeta + b))**n,
        n = 2 - tau / pi,

    where tau is the trailing-edge angle. tau = 0 gives the Joukowski
    airfoil (cusped TE). Coordinates are shifted and scaled so that the
    airfoil spans 0 <= x <= 1.

    Parameters
    ----------
    thickness : float
        Shift of the circle centre along the negative real axis, as a
        fraction of b (controls thickness).
    camber : float
        Shift of the circle centre along the positive imaginary axis, as a
        fraction of b (controls camber).
    te_angle_deg : float
        Trailing-edge angle in degrees.
    """

    def __init__(self, thickness=0.1, camber=0.05, te_angle_deg=10.0, b=1.0):
        self.b = b
        self.n = 2.0 - np.radians(te_angle_deg) / np.pi
        self.mu = complex(-thickness * b, camber * b)
        self.R = abs(b - self.mu)
        self.beta = np.arcsin(self.mu.imag / self.R)
        z = self._map(self._zeta(np.linspace(0, 2 * np.pi, 4001)[1:-1]))
        self.x_le = z.real.min()
        self.chord = z.real.max() - self.x_le

    # -- conformal map -----------------------------------------------------
    def _zeta(self, s):
        """Points on the circle; s in (0, 2*pi) measured CCW from the TE."""
        return self.mu + self.R * np.exp(1j * (np.angle(self.b - self.mu) + s))

    def _powers(self, zeta, p):
        """(zeta - b)**p and (zeta + b)**p on a branch continuous along the
        surface (the principal branch is cut where the contour crosses the
        negative real axis, so angles are unwrapped)."""
        zm, zp = zeta - self.b, zeta + self.b
        am, ap = np.unwrap(np.angle(zm)), np.unwrap(np.angle(zp))
        return (np.abs(zm) ** p * np.exp(1j * p * am),
                np.abs(zp) ** p * np.exp(1j * p * ap))

    def _map(self, zeta):
        n, b = self.n, self.b
        pm, pp = self._powers(zeta, n)
        return n * b * (pp + pm) / (pp - pm)

    def _dzdzeta(self, zeta):
        n, b = self.n, self.b
        pm, pp = self._powers(zeta, n)
        qm, qp = self._powers(zeta, n - 1)
        return 4 * n**2 * b**2 * qm * qp / (pp - pm) ** 2

    # -- public API ----------------------------------------------------------
    def nodes(self, n_panels: int = 160):
        """Surface nodes, CCW from the TE, uniformly spaced on the circle."""
        s = np.linspace(0, 2 * np.pi, n_panels + 1)
        z = np.empty(n_panels + 1, complex)
        z[1:-1] = self._map(self._zeta(s[1:-1]))
        z[0] = z[-1] = self.n * self.b  # trailing edge
        z = (z - self.x_le) / self.chord
        return z.real.copy(), z.imag.copy()

    def _circulation(self, alpha_deg):
        # clockwise-positive circulation fixed by the Kutta condition, V = 1
        return 4 * np.pi * self.R * np.sin(np.radians(alpha_deg) + self.beta)

    def exact_cl(self, alpha_deg: float) -> float:
        """Exact lift coefficient, Cl = 2 Gamma / (V c)."""
        return 2 * self._circulation(alpha_deg) / self.chord

    def exact_cp(self, alpha_deg: float, n: int = 600):
        """Exact surface pressure coefficient, returns (x, y, cp)."""
        a = np.radians(alpha_deg)
        gam = self._circulation(alpha_deg)
        zeta = self._zeta(np.linspace(0, 2 * np.pi, n + 1)[1:-1])
        zr = zeta - self.mu
        dF = (np.exp(-1j * a) - self.R**2 * np.exp(1j * a) / zr**2
              + 1j * gam / (2 * np.pi * zr))
        w = dF / self._dzdzeta(zeta)
        z = (self._map(zeta) - self.x_le) / self.chord
        return z.real, z.imag, 1 - np.abs(w) ** 2


def joukowski(thickness=0.1, camber=0.05, b=1.0):
    """Joukowski airfoil: the Kármán-Trefftz family with a cusped TE."""
    return KarmanTrefftzAirfoil(thickness, camber, te_angle_deg=0.0, b=b)
