"""Classical thin airfoil theory, used as an analytical reference."""

import numpy as np
from scipy.integrate import quad


def naca4_camber_slope(code: str):
    m = int(code[0]) / 100.0
    p = int(code[1]) / 10.0

    def dyc(x):
        if m == 0 or p == 0:
            return 0.0
        if x < p:
            return 2 * m / p**2 * (p - x)
        return 2 * m / (1 - p) ** 2 * (p - x)

    return dyc, p


def zero_lift_angle(code: str) -> float:
    """Zero-lift angle of attack in degrees for a NACA 4-digit camber line."""
    dyc, p = naca4_camber_slope(code)
    f = lambda th: dyc(0.5 * (1 - np.cos(th))) * (np.cos(th) - 1)
    if p > 0:
        th_p = np.arccos(1 - 2 * p)
        val = quad(f, 0, th_p)[0] + quad(f, th_p, np.pi)[0]
    else:
        val = quad(f, 0, np.pi)[0]
    return np.degrees(-val / np.pi)


def cl(code: str, alpha_deg):
    """Thin airfoil lift coefficient: 2*pi*(alpha - alpha_L0)."""
    return 2 * np.pi * np.radians(np.asarray(alpha_deg) - zero_lift_angle(code))


def cm_quarter_chord(code: str) -> float:
    """Thin airfoil c/4 moment coefficient (independent of alpha)."""
    dyc, p = naca4_camber_slope(code)
    a1 = lambda th: dyc(0.5 * (1 - np.cos(th))) * np.cos(th)
    a2 = lambda th: dyc(0.5 * (1 - np.cos(th))) * np.cos(2 * th)
    pts = [np.arccos(1 - 2 * p)] if p > 0 else None
    A1 = 2 / np.pi * quad(a1, 0, np.pi, points=pts)[0]
    A2 = 2 / np.pi * quad(a2, 0, np.pi, points=pts)[0]
    return np.pi / 4 * (A2 - A1)
