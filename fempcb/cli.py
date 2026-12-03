"""Command line: quick impedance numbers.  Dimensions are in millimetres."""
from __future__ import annotations

import argparse

import numpy as np

from . import presets
from .tline import write_touchstone

MM = 1e-3


def _common(p):
    p.add_argument("--w", type=float, required=True, help="trace width, mm")
    p.add_argument("--t", type=float, default=0.035, help="trace thickness, mm")
    p.add_argument("--er", type=float, required=True, help="relative permittivity")
    p.add_argument("--tand", type=float, default=0.0, help="loss tangent")
    p.add_argument("--s", type=float, help="gap for a coupled pair, mm")
    p.add_argument("--f", type=float, help="frequency for loss figures, Hz")
    p.add_argument("--refine", type=float, default=1.0, help="mesh refinement (default 1)")
    p.add_argument("--length", type=float, help="line length in mm for a Touchstone export")
    p.add_argument("--fmax", type=float, default=20e9, help="top frequency of the export, Hz")
    p.add_argument("--out", help="Touchstone file to write (needs --length)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fempcb", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ms = sub.add_parser("microstrip", help="microstrip or edge-coupled microstrip pair")
    _common(ms)
    ms.add_argument("--h", type=float, required=True, help="dielectric height, mm")
    ms.add_argument("--mask", type=float, default=0.0, help="solder mask thickness, mm")
    sl = sub.add_parser("stripline", help="stripline or edge-coupled stripline pair")
    _common(sl)
    sl.add_argument("--b", type=float, required=True, help="plane-to-plane spacing, mm")
    sl.add_argument("--h1", type=float, help="trace height above lower plane, mm (default centred)")
    a = ap.parse_args(argv)

    n = 2 if a.s is not None else 1
    s = a.s * MM if a.s is not None else None
    if a.cmd == "microstrip":
        xs = presets.microstrip(a.w * MM, a.h * MM, a.er, a.t * MM, a.tand, n=n, s=s,
                                mask_t=a.mask * MM)
    else:
        xs = presets.stripline(a.w * MM, a.b * MM, a.er, a.t * MM, a.tand, n=n, s=s,
                               h1=None if a.h1 is None else a.h1 * MM)
    tl = xs.solve(refine=a.refine)
    print(f"mesh: {tl.mesh.n_nodes} nodes, {tl.mesh.n_tris} triangles")
    print(tl.summary(a.f))
    if a.out:
        if not a.length:
            ap.error("--out needs --length")
        freqs = np.linspace(a.fmax / 400, a.fmax, 400)
        write_touchstone(a.out, freqs, tl.sparams(freqs, a.length * MM))
        print(f"wrote {a.out} ({2 * tl.n} ports, {len(freqs)} points)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
