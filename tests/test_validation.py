"""Regression tests against analytical solutions. Run with `pytest`."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from panelmethod import (cylinder, naca4, KarmanTrefftzAirfoil,
                         PanelGeometry, solve, thin_airfoil)


def test_cylinder_matches_exact_cp():
    x, y = cylinder(64)
    s = solve(PanelGeometry(x, y), 0.0, lifting=False)
    theta = np.arctan2(s.yc, s.xc)
    assert np.allclose(s.cp, 1 - 4 * np.sin(theta) ** 2, atol=1e-10)
    assert abs(s.cl) < 1e-10


@pytest.mark.parametrize("alpha", [0.0, 5.0, 10.0])
def test_karman_trefftz_lift(alpha):
    foil = KarmanTrefftzAirfoil(0.1, 0.05, te_angle_deg=10.0)
    s = solve(PanelGeometry(*foil.nodes(400)), alpha)
    assert s.cl == pytest.approx(foil.exact_cl(alpha), rel=1e-2)


def test_convergence_is_first_order():
    foil = KarmanTrefftzAirfoil(0.1, 0.05, te_angle_deg=10.0)
    exact = foil.exact_cl(5.0)
    e1 = abs(solve(PanelGeometry(*foil.nodes(200)), 5.0).cl - exact)
    e2 = abs(solve(PanelGeometry(*foil.nodes(400)), 5.0).cl - exact)
    assert 1.7 < e1 / e2 < 2.3


def test_symmetric_airfoil_has_no_lift_at_zero_alpha():
    s = solve(PanelGeometry(*naca4("0012", 120)), 0.0)
    assert abs(s.cl) < 1e-8
    assert abs(s.cm) < 1e-8


def test_pressure_and_circulation_lift_agree():
    s = solve(PanelGeometry(*naca4("2412", 200)), 4.0)
    assert s.cl == pytest.approx(s.cl_kj, rel=2e-2)


def test_dalembert_paradox():
    s = solve(PanelGeometry(*naca4("4412", 200)), 6.0)
    assert abs(s.cd) < 2e-3


def test_thin_airfoil_reference_values():
    # textbook value for the NACA 2412 camber line: alpha_L0 ~ -2.08 deg
    assert thin_airfoil.zero_lift_angle("2412") == pytest.approx(-2.077, abs=1e-2)
    assert thin_airfoil.zero_lift_angle("0012") == pytest.approx(0.0, abs=1e-12)
