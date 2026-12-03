# fempcb — a small finite-element PCB simulator

A self-contained 2-D finite-element solver for the three questions that come up
on almost every board:

| Question | Solver | What you get |
|---|---|---|
| What is the impedance of this trace or pair? | `CrossSection` | Z0, Zdiff, effective permittivity, L and C matrices, dielectric and conductor loss, crosstalk coefficients, S-parameters, Touchstone export |
| How much voltage does this plane lose? | `PlaneDC` | voltage map, current density, copper loss, voltage at each load |
| How hot does the board get? | `ThermalBoard` | temperature map with convection, fixed-temperature mounts, and coupling to the copper's self-heating |

It is written in Python on top of NumPy and SciPy only. The mesher, the
element assembly and the solvers are all in this repository — about 1,250 lines
that can be read in one sitting.

![microstrip](docs/img/microstrip.png)

## Install

```bash
pip install git+https://github.com/Melihakbulut221/fem-pcb-sim
```

or clone the repository and run `pip install -e ".[dev]"`. Python 3.9 or newer.

## Quick start

### Impedance from the command line

Dimensions are in millimetres.

```bash
fempcb microstrip --w 0.36 --h 0.2 --t 0.035 --er 4.3 --tand 0.02 --f 5e9
```

```text
mesh: 86760 nodes, 172320 triangles
Z0       =   49.785 ohm
eps_eff  =   3.1186
delay    =   5.8906 ns/m
C        =  118.321 pF/m
L        =  293.260 nH/m
loss @ 5 GHz = 18.012 dB/m (conductor 3.977, dielectric 14.035)
```

Add `--s 0.18` for an edge-coupled pair, use `fempcb stripline --b ...` for
striplines, and `--length 100 --out pair.s4p` to write S-parameters.

### Impedance from Python

```python
from fempcb import CrossSection, mm, um

xs = CrossSection(width=6 * mm, height=3 * mm)        # grounded box
xs.add_dielectric(0, 0.2 * mm, eps_r=4.3, tand=0.02)   # laminate
xs.add_trace("p", x_center=2.85 * mm, y_bottom=0.2 * mm, w=0.15 * mm, t=35 * um)
xs.add_trace("n", x_center=3.15 * mm, y_bottom=0.2 * mm, w=0.15 * mm, t=35 * um)

line = xs.solve()
print(line.summary())
print(line.pair()["z_diff"])

S = line.sparams(freqs=[1e9, 5e9, 10e9], length=50 * mm)   # (3, 4, 4)
```

`fempcb.presets.microstrip(...)` and `fempcb.presets.stripline(...)` build the
common cases, including coupled lines and solder mask.

### IR drop and temperature

```python
from fempcb import Board, PlaneDC, ThermalBoard, effective_k, solve_electrothermal, mm, oz

board = Board().add_rect(0, 0, 60 * mm, 18 * mm).add_rect(40 * mm, 0, 60 * mm, 50 * mm)
board.cut_circle(31 * mm, 9 * mm, 0.8 * mm)            # an anti-pad

dc = PlaneDC(board, thickness=2 * oz)
dc.add_source("VRM", (2 * mm, 5 * mm, 6 * mm, 13 * mm), voltage=1.0)
dc.add_sink("CPU", (44 * mm, 34 * mm, 56 * mm, 46 * mm), current=25.0)
print(dc.solve(h=0.25 * mm).summary())

k, t = effective_k([(2 * oz, 1.0), (1.5 * mm, 0.0), (2 * oz, 0.6)])
thermal = ThermalBoard(board, k, t, h_top=10, h_bot=10, t_amb=40)
dc_hot, temp, iterations = solve_electrothermal(dc, thermal, h=0.25 * mm)
```

![ir drop](docs/img/ir_drop.png)

In this example the plane loses 24 mV at 20 °C copper; once the copper's own
heating is fed back the drop is 30 mV and the board peaks at 98 °C.

## Examples

| Script | Shows |
|---|---|
| [`examples/01_microstrip.py`](examples/01_microstrip.py) | field map, Z0 versus width against Hammerstad–Jensen, loss versus frequency |
| [`examples/02_diffpair.py`](examples/02_diffpair.py) | microstrip pair with solder mask versus stripline pair: modes, insertion loss, NEXT/FEXT, `.s4p` export |
| [`examples/03_ir_drop.py`](examples/03_ir_drop.py) | L-shaped power plane with via anti-pads and a slot, electro-thermal coupling |

![diff pair](docs/img/diffpair.png)

The lower-right plot shows the textbook result: the stripline pair has almost
no far-end crosstalk because its dielectric is homogeneous, while the
microstrip pair's odd and even modes travel at different speeds and the
coupling builds up along the line.

## Validation

`pytest` runs 29 tests, most of them against closed-form results:

| Case | Reference | Agreement |
|---|---|---|
| Linear potential on any mesh | exact | round-off |
| Poisson problem, manufactured solution | exact | second-order convergence |
| Parallel-plate line: C, L, skin-effect R | exact | 1e-9 |
| Two-layer capacitor with one lossy layer: C and effective tan δ | exact | 1e-9 |
| Stripline, w/b = 0.2, 0.5, 1.0 | exact conformal map (Cohn) | better than 0.4 % |
| Edge-coupled stripline, even and odd mode | exact conformal map (Cohn) | better than 0.4 % |
| Microstrip, w/h = 0.5, 1.8, 4.0 | Hammerstad–Jensen (itself about 0.2 %) | better than 1 % |
| Copper strip resistance | L / (σ t W) | 1e-9 |
| Cooling fin: temperature profile and base heat flow | cosh solution | 0.02 K, 0.1 % |
| Current and energy balance (DC, thermal, electro-thermal) | conservation | 1e-6 |
| S-parameters | reciprocity, passivity, matched lossless delay | 1e-9 |

At the default mesh (`refine=1`) the stripline impedance is 0.18 % below the
exact value; `refine=2` roughly halves that at four times the run time.

## How it works

**One equation.** Every solver discretises `−∇·(k ∇u) + c u = f` with linear
triangles: `k` is the permittivity, the sheet conductance `σ t`, or `k t` for
heat; `c` is the convection coefficient. See [`fempcb/fem.py`](fempcb/fem.py).

**Mesh.** PCB geometry is rectilinear, so the mesh is a tensor grid whose
lines snap to every edge and whose spacing shrinks geometrically towards
conductor edges, where the field is singular. A trace corner is resolved down
to a thousandth of the smallest feature for a few tens of thousands of nodes.
See [`fempcb/mesh.py`](fempcb/mesh.py).

**Transmission lines.** The cross-section is solved once per conductor with
the real dielectrics and once in air. The energy form `C = Uᵀ K U` gives the
capacitance matrices, `L = μ₀ε₀ C₀⁻¹`, and the same form with the imaginary
part of the permittivity gives `G`. Conductor loss integrates the surface
current of the air solution over every conductor surface, including the
reference planes. Multi-conductor S-parameters come from the modal
decomposition of `(R + jωL)(G + jωC)`.

## Limits

- Quasi-TEM: valid while the cross-section is small against the wavelength.
  No dispersion, no radiation, no vias.
- Rectangular conductors only; etch-angle trapezoids are not modelled.
- Conductor loss assumes developed skin effect and is the slowest quantity to
  converge (a few percent at the default mesh). Roughness is the Hammerstad
  correction, which saturates at a factor of two.
- The window walls are metal or magnetic walls. Open structures are modelled
  by a large box; the presets choose the margins.
- `PlaneDC` and `ThermalBoard` are single-layer sheet models. Circular
  cut-outs are stair-stepped on the grid, and the thermal model shares the
  outline of the copper shape it is coupled to.

## Tests

```bash
pip install -e ".[dev]"
```

```bash
pytest
```

## License

MIT
