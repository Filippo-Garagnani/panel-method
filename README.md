# 2D Panel Method for Airfoils

A from-scratch implementation of the **Hess–Smith panel method** for
incompressible, inviscid flow around 2D bodies, written in Python/NumPy.
The solver is **validated against exact analytical solutions** and its
order of convergence is measured.

![NACA 2412 pressure distribution](results/figures/naca2412_cp.png)

## Highlights

- Constant-strength source panels + a uniform vortex distribution, closed by
  the **Kutta condition** at the trailing edge
- Lift, pressure drag and pitching moment from surface pressure integration,
  plus an independent lift estimate from the **Kutta–Joukowski theorem**
- Geometry generators: NACA 4-digit (cosine spacing, closed TE), circular
  cylinder, **Kármán–Trefftz / Joukowski** airfoils with their exact solution
- Validation against exact solutions, a grid-convergence study and
  automated regression tests (`pytest`)

## Method

The body surface is discretised into *N* straight panels. Each panel carries a
constant source strength σⱼ, and all panels share one constant vortex
strength γ. The *N* + 1 unknowns come from:

1. **Flow tangency**: zero normal velocity at each panel midpoint

$$\sum_j A^n_{ij}\,\sigma_j + \gamma \sum_j B^n_{ij} + \mathbf{V}_\infty\cdot\mathbf{n}_i = 0, \qquad i = 1,\dots,N$$

2. **Kutta condition**: equal tangential speed on the two trailing-edge panels,
   $V_{t,1} + V_{t,N} = 0$

The influence coefficients are evaluated analytically in each panel's local
frame. The surface pressure follows from Bernoulli, $C_p = 1 - (V_t/V_\infty)^2$.

Reference: J. Katz & A. Plotkin, *Low-Speed Aerodynamics*, 2nd ed., Cambridge
University Press, 2001.

## Validation

### 1. Circular cylinder (non-lifting)

The exact solution is $C_p = 1 - 4\sin^2\theta$. With 32 panels the
solution matches it to machine precision.

![Cylinder](results/figures/cylinder_cp.png)

### 2. Kármán–Trefftz airfoil (lifting)

A conformal map gives the exact potential flow around this airfoil family,
including the lift fixed by the Kutta condition. The test case has 10%
thickness parameter, 5% camber parameter and a 10° trailing-edge angle, at α = 5°.

![Kármán–Trefftz](results/figures/karman_trefftz_cp.png)

### 3. Grid convergence

| Panels N | C<sub>l</sub> error, pressure integration | C<sub>l</sub> error, Kutta–Joukowski |
|---:|---:|---:|
| 25   | 8.39 % | 2.60 % |
| 50   | 4.49 % | 1.20 % |
| 100  | 2.28 % | 0.54 % |
| 200  | 1.12 % | 0.22 % |
| 400  | 0.54 % | 0.09 % |
| 800  | 0.26 % | 0.03 % |
| 1600 | 0.13 % | 0.01 % |

The pressure-integrated lift converges at **first order**, as expected for
constant-strength panels with midpoint collocation. The circulation-based
estimate is more accurate at every resolution.

![Convergence](results/figures/convergence.png)

## Results: NACA 4-digit airfoils

![Lift curves](results/figures/naca_lift_curves.png)

| Airfoil | dC<sub>l</sub>/dα [1/rad] | α<sub>L=0</sub> panel | α<sub>L=0</sub> thin airfoil | C<sub>m,c/4</sub> panel | C<sub>m,c/4</sub> thin airfoil |
|---|---:|---:|---:|---:|---:|
| NACA 0012 | 6.88 |  0.00° |  0.00° | −0.005 |  0.000 |
| NACA 2412 | 6.87 | −2.14° | −2.08° | −0.060 | −0.053 |
| NACA 4412 | 6.85 | −4.28° | −4.15° | −0.115 | −0.106 |

*C<sub>m,c/4</sub> for the panel method is averaged over −4° ≤ α ≤ 12°.*

Observations:

- The zero-lift angle and the moment coefficient are governed by **camber**
  and agree well with thin airfoil theory.
- **Thickness** raises the lift slope by about 9–10% above the thin-airfoil
  value of 2π. This is a known inviscid effect. In real flow, viscous effects
  largely offset it.
- In inviscid flow the pressure drag is zero (d'Alembert's paradox). The
  solver recovers C<sub>d</sub> ≈ 10⁻⁴, a useful check of the force integration.

## Limitations

This is a **potential-flow** model. It does not predict viscous drag,
boundary-layer separation or stall, and it is only valid at low Mach numbers.
Natural extensions are listed in the roadmap below.

## Usage

```bash
pip install -r requirements.txt

python examples/01_validation_cylinder.py
python examples/02_validation_karman_trefftz.py
python examples/03_naca_polars.py     # figures are saved in results/figures/
pytest                                 # run the validation tests
```

```python
from panelmethod import naca4, PanelGeometry, solve

geom = PanelGeometry(*naca4("2412", n_panels=200))
sol = solve(geom, alpha_deg=4.0)
print(sol.cl, sol.cm)        # 0.738, -0.060
```

## Repository structure

```
panelmethod/
├── geometry.py       NACA 4-digit, cylinder, Kármán–Trefftz (+ exact solution)
├── solver.py         Hess–Smith influence coefficients, linear system, forces
└── thin_airfoil.py   thin airfoil theory reference values
examples/             scripts that reproduce every figure in this README
tests/                regression tests against analytical solutions
results/figures/      generated plots
```

## Roadmap

- [ ] Comparison with experimental data (Abbott & von Doenhoff) and XFOIL
- [ ] Linear-vorticity panels (second-order accuracy)
- [ ] Viscous–inviscid coupling with an integral boundary-layer method
- [ ] Prandtl–Glauert compressibility correction
- [ ] Multi-element airfoils (slat/flap)

## License

MIT, see [LICENSE](LICENSE).
