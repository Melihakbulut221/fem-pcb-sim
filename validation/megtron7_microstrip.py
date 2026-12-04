"""fempcb against measurement: two Megtron 7 microstrips, multiline-TRL.

Measured propagation constant: Hatab et al., public raw wave data (BSD-3),
reduced with their TUG mTRL algorithm in the roughness study next to this
project (``puruzluluk_makale/sonuclar/gamma_{50,30}.npz``).  The prediction
uses only what a designer has before measuring: nominal drawing dimensions,
datasheet Dk and Df, textbook copper.  Nothing is fitted.

    PYTHONPATH=. python validation/megtron7_microstrip.py [folder with gamma_*.npz]
"""
import json
import os
import sys

import numpy as np

from fempcb import presets

C0 = 299792458.0
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "puruzluluk_makale", "sonuclar")
KITS = {"50": 94e-6, "30": 209e-6}            # kit name (ohm) -> nominal track width
H, T, DK, DF, SIGMA = 48e-6, 13e-6, 3.03, 0.00244, 5.8e7
FREQS = [5e9, 10e9, 20e9, 40e9, 60e9]
NP_DB = 20 / np.log(10)

rows = []
for kit, w in KITS.items():
    d = np.load(os.path.join(DATA, f"gamma_{kit}.npz"))
    f, g = d["f"], d["gamma_tug"]
    line = presets.microstrip(w, H, DK, T, DF, sigma=SIGMA).solve(refine=1.0)
    for fq in FREQS:
        sel = np.abs(f - fq) <= 1.5e9                      # the measurement has a ~2 GHz ripple: average over it
        a_meas = float(np.mean(g[sel].real)) * NP_DB       # dB/m
        e_meas = float(np.mean((g[sel].imag * C0 / (2 * np.pi * f[sel])) ** 2))
        out = {"kit_ohm": int(kit), "width_um": w * 1e6, "f_ghz": fq / 1e9, "alpha_meas_db_m": a_meas, "eps_eff_meas": e_meas}
        for label, rq in (("smooth", 0.0), ("rq0.4um", 0.4e-6)):
            gam, z0 = line.gamma_z0(fq, rq)
            out[f"alpha_{label}_db_m"] = float(np.real(gam)) * NP_DB
            out[f"eps_eff_{label}"] = float((np.imag(gam) * C0 / (2 * np.pi * fq)) ** 2)
        out["z0_ohm"] = float(np.real(z0))
        rows.append(out)

print(f"{'kit':>4}{'f':>6}{'eps_eff meas':>14}{'fempcb':>9}{'err':>8}{'loss meas':>12}{'smooth':>9}{'err':>8}{'Rq 0.4':>9}{'err':>8}")
for r in rows:
    de = 100 * (r["eps_eff_smooth"] / r["eps_eff_meas"] - 1)
    ds = 100 * (r["alpha_smooth_db_m"] / r["alpha_meas_db_m"] - 1)
    dr = 100 * (r["alpha_rq0.4um_db_m"] / r["alpha_meas_db_m"] - 1)
    print(f"{r['kit_ohm']:>4}{r['f_ghz']:>6.0f}{r['eps_eff_meas']:>14.3f}{r['eps_eff_smooth']:>9.3f}{de:>+7.1f}%"
          f"{r['alpha_meas_db_m']:>10.1f} dB{r['alpha_smooth_db_m']:>9.1f}{ds:>+7.1f}%{r['alpha_rq0.4um_db_m']:>9.1f}{dr:>+7.1f}%")
with open(os.path.join(HERE, "megtron7_microstrip.json"), "w") as fh:
    json.dump(rows, fh, indent=1)
