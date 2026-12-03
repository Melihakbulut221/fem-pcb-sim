"""50-ohm microstrip on FR-4: field map, impedance versus width, loss."""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fempcb import analytic, mm, presets
from fempcb.plot import plot_xsection

OUT = pathlib.Path(__file__).resolve().parent.parent / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)

h, er, tand, t = 0.2 * mm, 4.3, 0.02, 0.035 * mm

tl = presets.microstrip(0.36 * mm, h, er, t=t, tand=tand).solve()
print(f"mesh: {tl.mesh.n_nodes} nodes")
print(tl.summary(5e9))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
xs = tl.xsection
xc = xs.width / 2
plot_xsection(tl, ax=axes[0], window=(xc - 1.2 * mm, xc + 1.2 * mm, 0, 1.0 * mm))
axes[0].set_title(f"Microstrip potential, Z0 = {tl.z0:.1f} ohm")

widths = np.linspace(0.1, 0.8, 8) * mm
z_fem = [presets.microstrip(w, h, er).solve(refine=0.7).z0 for w in widths]
z_fem_t = [presets.microstrip(w, h, er, t=t).solve(refine=0.7).z0 for w in widths]
wf = np.linspace(0.1, 0.8, 100) * mm
axes[1].plot(wf / mm, analytic.microstrip_hammerstad(wf, h, er)[0], "k-", label="Hammerstad-Jensen, t = 0")
axes[1].plot(widths / mm, z_fem, "o", label="FEM, t = 0")
axes[1].plot(widths / mm, z_fem_t, "s", label="FEM, t = 35 um")
axes[1].set(xlabel="trace width (mm)", ylabel="Z0 (ohm)", title="h = 0.2 mm, er = 4.3")
axes[1].grid(alpha=0.3)
axes[1].legend()

f = np.logspace(8, 10.5, 60)
tot, cond, diel = np.array([tl.attenuation_db(x) for x in f]).T
axes[2].loglog(f / 1e9, tot / 100, label="total")
axes[2].loglog(f / 1e9, cond / 100, "--", label="conductor (smooth copper)")
axes[2].loglog(f / 1e9, diel / 100, "--", label="dielectric, tan d = 0.02")
axes[2].set(xlabel="frequency (GHz)", ylabel="attenuation (dB/cm)", title="Loss of the 0.36 mm line")
axes[2].grid(alpha=0.3, which="both")
axes[2].legend()
fig.tight_layout()
fig.savefig(OUT / "microstrip.png", dpi=130)
print("wrote", OUT / "microstrip.png")
