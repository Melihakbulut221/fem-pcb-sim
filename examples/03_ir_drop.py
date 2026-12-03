"""IR drop of a 1 V / 25 A rail on an L-shaped 2 oz plane, then the same
plane with self-heating of the copper taken into account."""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fempcb import Board, PlaneDC, ThermalBoard, effective_k, mm, oz, solve_electrothermal
from fempcb.plot import plot_nodal, plot_tri

OUT = pathlib.Path(__file__).resolve().parent.parent / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)

# L-shaped pour: VRM at lower left, processor at upper right
board = Board()
board.add_rect(0, 0, 60 * mm, 18 * mm)
board.add_rect(40 * mm, 0, 60 * mm, 50 * mm)
# a row of via anti-pads from a connector crossing the neck, and a slot
for k in range(7):
    board.cut_circle(31 * mm, (2.5 + 2.2 * k) * mm, 0.8 * mm)
board.cut_rect(44 * mm, 24 * mm, 52 * mm, 25 * mm)

cu = 2 * oz
dc = PlaneDC(board, thickness=cu)
dc.add_source("VRM", (2 * mm, 5 * mm, 6 * mm, 13 * mm), 1.000)
dc.add_sink("CPU", (44 * mm, 34 * mm, 56 * mm, 46 * mm), 25.0)

h = 0.25 * mm
cold = dc.solve(h)
print(f"mesh: {cold.mesh.n_nodes} nodes")
print("--- copper at 20 C ---")
print(cold.summary())

k_eff, thick = effective_k([(cu, 1.0), (1.5 * mm, 0.0), (cu, 0.6)])
th = ThermalBoard(board, k_eff, thick, h_top=10.0, h_bot=10.0, t_amb=40.0)
th.add_heat("CPU", (44 * mm, 34 * mm, 56 * mm, 46 * mm), 0.8)   # heat leaking into the board
hot, temp, n_iter = solve_electrothermal(dc, th, h)
print(f"--- with self-heating ({n_iter} iterations) ---")
print(hot.summary())
print(temp.summary())

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
plot_nodal(hot.mesh, (1.0 - hot.voltage) * 1e3, ax=axes[0], cmap="viridis", label="drop (mV)", levels=15)
axes[0].set_title(f"IR drop, 25 A: {1e3 * (1 - hot.sink_voltage['CPU']):.1f} mV at the load")
plot_tri(hot.mesh, hot.j_mag / cu * 1e-6, ax=axes[1], label="current density (A/mm2)",
         vmax=np.percentile(hot.j_mag / cu * 1e-6, 99.5))
axes[1].set_title("Current crowding at the via row and the slot")
plot_nodal(temp.mesh, temp.temperature, ax=axes[2], cmap="inferno", label="T (C)", levels=12)
axes[2].set_title(f"Board temperature, peak {temp.t_max:.1f} C (ambient 40 C)")
for a in axes:
    a.set_xlabel("x (mm)")
    a.set_ylabel("y (mm)")
fig.tight_layout()
fig.savefig(OUT / "ir_drop.png", dpi=130)
print("wrote", OUT / "ir_drop.png")
