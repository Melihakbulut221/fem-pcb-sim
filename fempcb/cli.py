"""Command line: impedance, trace heating, IR drop and board temperature.
Dimensions are in millimetres."""
from __future__ import annotations

import argparse

import numpy as np

from . import presets
from .analytic import ipc2221_rise
from .boardfile import plot_board, run_board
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
    g = p.add_argument_group("thermal (needs --t > 0)")
    g.add_argument("--current", type=float, help="trace current in A: report the temperature rise")
    g.add_argument("--tamb", type=float, default=25.0, help="ambient temperature, C")
    g.add_argument("--hconv", type=float, default=10.0, help="convection coefficient, W/m2/K")
    g.add_argument("--board-width", type=float, default=50.0,
                   help="board width available for heat spreading, mm")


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
    bd = sub.add_parser("board", help="IR drop and/or temperature of a board described in JSON")
    bd.add_argument("file", help="JSON board description (see fempcb/boardfile.py)")
    bd.add_argument("--plot", help="PNG file for the voltage and temperature maps")
    a = ap.parse_args(argv)

    if a.cmd == "board":
        res = run_board(a.file)
        if "dc" in res:
            print(f"mesh: {res['dc'].mesh.n_nodes} nodes")
            print("IR drop" + (f" (electro-thermal, {res['iterations']} iterations)"
                               if "iterations" in res else ""))
            print(res["dc"].summary())
        if "thermal" in res:
            print("Temperature")
            print(res["thermal"].summary())
        if a.plot:
            plot_board(res, a.plot)
            print(f"wrote {a.plot}")
        return 0

    n = 2 if a.s is not None else 1
    s = a.s * MM if a.s is not None else None
    margin = None
    if a.current is not None:   # widen the window to the board that spreads the heat
        if a.t <= 0:
            ap.error("--current needs a trace thickness --t > 0")
        span = n * a.w + (n - 1) * (a.s or 0.0)
        margin = max(0.5 * (a.board_width - span), 2.0 * span) * MM
    if a.cmd == "microstrip":
        xs = presets.microstrip(a.w * MM, a.h * MM, a.er, a.t * MM, a.tand, n=n, s=s,
                                mask_t=a.mask * MM, margin=margin)
    else:
        xs = presets.stripline(a.w * MM, a.b * MM, a.er, a.t * MM, a.tand, n=n, s=s,
                               h1=None if a.h1 is None else a.h1 * MM, margin=margin)
    tl = xs.solve(refine=a.refine)
    print(f"mesh: {tl.mesh.n_nodes} nodes, {tl.mesh.n_tris} triangles")
    print(tl.summary(a.f))
    if a.current is not None:
        th = xs.thermal(h_top=a.hconv, h_bot=a.hconv, t_amb=a.tamb)
        print(f"--- self-heating, {a.board_width:g} mm of board, h = {a.hconv:g} W/m2/K ---")
        print(th.summary(a.current))
        ipc = ipc2221_rise(a.current, a.w * MM, a.t * MM, internal=a.cmd == "stripline")
        print(f"IPC-2221 chart (no planes) would give a rise of {ipc:.1f} K")
    if a.out:
        if not a.length:
            ap.error("--out needs --length")
        freqs = np.linspace(a.fmax / 400, a.fmax, 400)
        write_touchstone(a.out, freqs, tl.sparams(freqs, a.length * MM))
        print(f"wrote {a.out} ({2 * tl.n} ports, {len(freqs)} points)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
