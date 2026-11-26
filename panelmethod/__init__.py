"""panelmethod: a 2D Hess-Smith panel method for airfoils."""

from .geometry import naca4, cylinder, KarmanTrefftzAirfoil, joukowski
from .solver import PanelGeometry, Solution, solve, polar
from . import thin_airfoil

__all__ = ["naca4", "cylinder", "KarmanTrefftzAirfoil", "joukowski", "PanelGeometry",
           "Solution", "solve", "polar", "thin_airfoil"]
__version__ = "0.1.0"
