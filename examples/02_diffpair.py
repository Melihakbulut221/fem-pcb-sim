"""Edge-coupled differential pairs: modes, crosstalk and S-parameters."""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fempcb import mm, presets, write_touchstone
from fempcb.plot import plot_xsection

OUT = pathlib.Path(__file__).resolve().parent.parent / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)

w, s, t = 0.12 * mm, 0.18 * mm, 0.017 * mm
h, er, tand = 0.1 * mm, 3.6, 0.008          # microstrip pair on a low-loss laminate
b = 0.3 * mm                                 # stripline pair, plane to plane

ms = presets.microstrip(w, h, er, t=t, tand=tand, n=2, s=s, mask_t=0.02 * mm).solve()
sl = presets.stripline(w, b, er, t=t, tand=tand, n=2, s=s).solve()
print("--- microstrip pair with solder mask ---")
print(ms.summary())
print("--- stripline pair ---")
print(sl.summary())

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
xc = ms.xsection.width / 2
plot_xsection(ms, drive=[1, -1], ax=axes[0, 0], window=(xc - 0.7 * mm, xc + 0.7 * mm, 0, 0.5 * mm))
axes[0, 0].set_title(f"Microstrip pair, odd mode: Zdiff = {ms.pair()['z_diff']:.1f} ohm")
xc = sl.xsection.width / 2
plot_xsection(sl, drive=[1, -1], ax=axes[0, 1], window=(xc - 0.7 * mm, xc + 0.7 * mm, 0, b))
axes[0, 1].set_title(f"Stripline pair, odd mode: Zdiff = {sl.pair()['z_diff']:.1f} ohm")

# single-ended 4-port S-parameters of 100 mm, then mixed-mode insertion loss
length = 100 * mm
f = np.linspace(50e6, 20e9, 400)
for tl, name, style in ((ms, "microstrip", "-"), (sl, "stripline", "--")):
    S = tl.sparams(f, length, z_ref=50.0, roughness_rq=0.5e-6)
    # ports: 1 = p near, 2 = n near, 3 = p far, 4 = n far
    sdd21 = 0.5 * (S[:, 2, 0] - S[:, 2, 1] - S[:, 3, 0] + S[:, 3, 1])
    fext = S[:, 3, 0]
    next_ = S[:, 1, 0]
    axes[1, 0].plot(f / 1e9, 20 * np.log10(np.abs(sdd21)), style, label=f"{name} SDD21")
    axes[1, 1].plot(f / 1e9, 20 * np.log10(np.abs(fext)), style, label=f"{name} FEXT (S41)")
    axes[1, 1].plot(f / 1e9, 20 * np.log10(np.abs(next_)), style, lw=0.8, label=f"{name} NEXT (S21)")
    write_touchstone(OUT.parent / f"pair_{name}_100mm.s4p", f, S)
axes[1, 0].set(xlabel="frequency (GHz)", ylabel="dB", title="Differential insertion loss, 100 mm")
axes[1, 1].set(xlabel="frequency (GHz)", ylabel="dB", ylim=(-60, 0),
               title="Coupling inside the pair (single-ended, 50 ohm ports)")
for a in axes[1]:
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "diffpair.png", dpi=130)
print("wrote", OUT / "diffpair.png")
