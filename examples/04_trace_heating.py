"""Trace self-heating on the impedance cross-section: temperature field,
ampacity versus width, and the effect of the reference plane."""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fempcb import analytic, mm, oz, presets
from fempcb.plot import plot_nodal

OUT = pathlib.Path(__file__).resolve().parent.parent / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)

h, er, t = 0.2 * mm, 4.3, oz
board = 50 * mm                      # board width available to spread the heat


def line(w):
    return presets.microstrip(w, h, er, t=t, margin=(board - w) / 2)


xs = line(1.0 * mm)
print(xs.solve(refine=0.5).summary())          # the same object gives the impedance
th = xs.thermal(t_amb=25.0)
print(th.summary(4.0))

fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
temp = th.field(4.0)
plot_nodal(th.mesh, temp, ax=axes[0], cmap="inferno", label="T (C)", levels=10)
axes[0].set_aspect("auto")
xc = xs.width / 2
axes[0].set(xlim=((xc - 3 * mm) * 1e3, (xc + 3 * mm) * 1e3), xlabel="x (mm)", ylabel="y (mm)",
            title=f"1 mm trace, 4 A: {th.solve(4.0)['temperature'][0]:.1f} C (y stretched)")

widths = np.array([0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0]) * mm
amp_plane = [line(w).thermal().ampacity(20.0) for w in widths]
amp_bare = [line(w).thermal(plane_t=0.0).ampacity(20.0) for w in widths]
area = widths * t / (25.4e-6) ** 2
amp_ipc = 0.048 * 20.0**0.44 * area**0.725
axes[1].loglog(widths / mm, amp_plane, "o-", label="FEM, over a 1 oz plane")
axes[1].loglog(widths / mm, amp_bare, "s-", label="FEM, no plane")
axes[1].loglog(widths / mm, amp_ipc, "k--", label="IPC-2221 external")
axes[1].set(xlabel="trace width (mm)", ylabel="current for a 20 K rise (A)",
            title="Ampacity, 1 oz trace, h = 0.2 mm")
from matplotlib.ticker import NullFormatter, ScalarFormatter
for axis, ticks in ((axes[1].xaxis, [0.2, 0.5, 1, 2, 3]), (axes[1].yaxis, [1, 2, 4, 8])):
    axis.set_ticks(ticks)
    axis.set_major_formatter(ScalarFormatter())
    axis.set_minor_formatter(NullFormatter())
axes[1].grid(alpha=0.3, which="both")
axes[1].legend()

cur = np.linspace(0.5, 7.5, 40)
for w, c in ((0.5 * mm, "C0"), (1.0 * mm, "C1"), (2.0 * mm, "C2")):
    m = line(w).thermal()
    ok = [i for i in cur if m.theta[0, 0] * i**2 * m.r20[0] * m.alpha < 0.95]
    axes[2].plot(ok, [m.solve(i)["rise"][0] for i in ok], c, label=f"w = {w / mm:g} mm")
    axes[2].plot(cur, analytic.ipc2221_rise(cur, w, t), c + ":", lw=1)
axes[2].set(xlabel="current (A)", ylabel="temperature rise (K)", ylim=(0, 100),
            title="Rise versus current (dotted: IPC-2221)")
axes[2].grid(alpha=0.3)
axes[2].legend()
fig.tight_layout()
fig.savefig(OUT / "trace_heating.png", dpi=130)
print("wrote", OUT / "trace_heating.png")
