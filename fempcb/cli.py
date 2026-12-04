"""fempcb: finite-element PCB analysis.

Read a KiCad, Altium, ODB++, IPC-2581, Gerber X2 or HyperLynx board and check its DC drop,
temperature and track impedance; or solve a single cross-section.
Dimensions are in millimetres."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from . import presets
from .analytic import ipc2221_rise
from .boardfile import plot_board, run_board
from .tline import write_touchstone

MM = 1e-3


def _version():
    from . import __version__
    return f"fempcb {__version__}"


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


def _pairs(items, what):
    """Parse REF=VALUE arguments."""
    out = []
    for it in items or []:
        ref, sep, val = it.rpartition("=")
        if not sep:
            raise ValueError(f"expected {what} as NAME=VALUE, got {it!r}")
        out.append((ref, float(val)))
    return out


def _layout_parsers(sub):
    p = sub.add_parser("info", help="summary of a board file: stackup, nets, likely power rails")
    p.add_argument("board")
    p.add_argument("--nets", action="store_true", help="list every net")
    p = sub.add_parser("convert", help="convert a board to HyperLynx .hyp or Altium .PcbDoc")
    p.add_argument("board")
    p.add_argument("out")
    p = sub.add_parser("init", help="write a starter project file for a board")
    p.add_argument("board")
    p.add_argument("-o", "--out", help="project file (default: <board>.fempcb.json)")
    p = sub.add_parser("run", help="run a project file and check every limit")
    p.add_argument("project", help="project file; or a board, for a first run on guessed sources and loads")
    p.add_argument("--report", help="HTML report to write (default: <project>.html)")
    p.add_argument("--json", help="JSON results to write")
    p.add_argument("--junit", help="JUnit XML to write (for CI)")
    p.add_argument("--no-report", action="store_true", help="skip the HTML report")
    p.add_argument("--open", action="store_true", help="open the report in the browser")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="change a value of the project for this run, e.g. thermal.ambient_c=70 or "
                        "rails.0.sinks.1.current=2.5 (repeatable)")
    p = sub.add_parser("dcdrop", help="DC drop of one net of a board")
    p.add_argument("board")
    p.add_argument("--net", required=True)
    p.add_argument("--source", action="append", required=True, metavar="PADS=VOLTS",
                   help="e.g. U3.2=3.3 or J1=12 (repeatable)")
    p.add_argument("--sink", action="append", required=True, metavar="PADS=AMPS",
                   help="e.g. U1=1.5 (repeatable)")
    p.add_argument("--pitch", type=float, help="raster pitch, mm")
    p.add_argument("--plot", help="PNG of the drop and current density")
    p = sub.add_parser("heat", help="temperature of a board from component powers")
    p.add_argument("board")
    p.add_argument("--power", action="append", required=True, metavar="REF=WATTS", help="repeatable")
    p.add_argument("--tamb", type=float, default=25.0)
    p.add_argument("--hconv", type=float, default=10.0, help="convection coefficient, W/m2/K")
    p.add_argument("--airflow", type=float, help="air speed in m/s (replaces --hconv)")
    p.add_argument("--emissivity", type=float, default=0.9)
    p.add_argument("--edge", action="append", metavar="SIDE=TEMP",
                   help="edge clamped to a chassis, e.g. left=40 (repeatable)")
    p.add_argument("--pitch", type=float, help="raster pitch, mm")
    p.add_argument("--plot", help="PNG of the temperature maps")
    p = sub.add_parser("props", help="copper coverage and equivalent thermal conductivity of a board, "
                                     "for a compact board in an airflow (CFD) model")
    p.add_argument("board")
    p.add_argument("--pitch", type=float, help="raster pitch in mm (default: automatic)")
    p.add_argument("--k-dielectric", type=float, default=0.3, help="laminate conductivity, W/m/K (default 0.3)")
    p.add_argument("--json", help="also write the numbers to this file")
    p = sub.add_parser("zscan", help="impedance of the routed tracks of a board")
    p.add_argument("board")
    p.add_argument("--nets", action="append", help="net name pattern, e.g. 'USB_*' (repeatable)")
    p.add_argument("--target", type=float, help="single-ended target in ohms, for the plot scale")
    p.add_argument("--limit", type=int, default=25, help="rows to print")
    p.add_argument("--plot", help="PNG of the tracks coloured by impedance")
    p.add_argument("--csv", help="CSV with every net")
    p = sub.add_parser("xtalk", help="crosstalk between tracks that run side by side")
    p.add_argument("board")
    p.add_argument("--nets", action="append", help="victim net name pattern, e.g. 'USB_*' (repeatable)")
    p.add_argument("--rise", type=float, default=1000.0, help="aggressor rise time, ps")
    p.add_argument("--max-gap", type=float, default=0.5, help="largest edge-to-edge gap looked at, mm")
    p.add_argument("--limit", type=int, default=25, help="rows to print")
    p = sub.add_parser("match", help="delay spread of a group of nets (bus, pair)")
    p.add_argument("board")
    p.add_argument("--nets", action="append", required=True, help="net name pattern, e.g. 'DDR_D*' (repeatable)")
    p.add_argument("--max-skew", type=float, help="allowed spread, ps")
    p = sub.add_parser("retvia", help="return path where signal nets change layer")
    p.add_argument("board")
    p.add_argument("--nets", action="append", help="net name pattern (repeatable; default every routed net)")
    p.add_argument("--max", type=float, default=3.0, help="largest distance to the return via, mm")
    p.add_argument("--limit", type=int, default=20, help="rows to print")
    p = sub.add_parser("clearance", help="spacing between nets at different voltages against IPC-2221B")
    p.add_argument("board")
    p.add_argument("--net", action="append", required=True, metavar="NAME=VOLTS",
                   help="net name or pattern and its voltage, e.g. 'VBUS=400' (repeatable)")
    p.add_argument("--others", type=float, help="voltage of every other net (default: only the named nets)")
    p.add_argument("--uncoated", action="store_true", help="outer layers without solder mask (column B2)")
    p.add_argument("--min", type=float, help="required spacing in mm instead of the IPC table")
    p.add_argument("--limit", type=int, default=20, help="rows to print")
    p = sub.add_parser("pdnz", help="impedance of a power plane with its decoupling capacitors")
    p.add_argument("board")
    p.add_argument("--net", required=True)
    p.add_argument("--port", action="append", required=True, help="part or pad that looks into the plane")
    p.add_argument("--ground", help="ground net (default: found by name)")
    p.add_argument("--fmin", type=float, default=1e5)
    p.add_argument("--fmax", type=float, default=2e9)
    p.add_argument("--esl", type=float, help="capacitor loop inductance, nH (default: from how each one is mounted)")
    p.add_argument("--esr", type=float, default=15.0, help="capacitor series resistance, mohm")
    p.add_argument("--target", type=float, help="target impedance in mohm, drawn on the plot")
    p.add_argument("--plot", help="PNG of |Z| against frequency")
    p = sub.add_parser("netsp", help="S-parameters of a routed net between two pads")
    p.add_argument("board")
    p.add_argument("--net", required=True)
    p.add_argument("--from", dest="start", required=True, help="pad at one end, e.g. U2.6")
    p.add_argument("--to", dest="end", required=True, help="pad at the other end")
    p.add_argument("--partner", help="other net of a differential pair: gives Sdd and the skew")
    p.add_argument("--zref", type=float, help="reference impedance (default 50, or 100 differential)")
    p.add_argument("--fmax", type=float, default=10e9)
    p.add_argument("--points", type=int, default=400)
    p.add_argument("--out", help="Touchstone .s2p file to write")
    p.add_argument("--plot", help="PNG of insertion and return loss")
    p.add_argument("--bitrate", type=float, help="bit rate in Gbit/s: adds the eye of the route (PRBS7)")
    p.add_argument("--rise", type=float, help="driver rise time for the eye, ps (default a quarter bit)")
    p.add_argument("--eye", help="PNG of the eye diagram")
    p = sub.add_parser("synth", help="track width for a target impedance on the board's stackup")
    p.add_argument("board")
    p.add_argument("--layer", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--z0", type=float, help="single-ended target, ohm")
    g.add_argument("--zdiff", type=float, help="differential target, ohm (needs --gap)")
    p.add_argument("--gap", type=float, help="edge-to-edge gap of the pair, mm")
    p.add_argument("--width", type=float, help="analyse this width in mm instead of solving for it")
    p.add_argument("--tolerance", action="store_true", help="also give the manufacturing spread")
    p.add_argument("--tol-percent", type=float, default=10.0, help="impedance tolerance for the yield")
    p = sub.add_parser("compare", help="compare two JSON results, e.g. two revisions of a board")
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--threshold", type=float, default=2.0, help="report values that moved more than this, percent")
    p = sub.add_parser("demo", help="copy the demo board and its project into a folder")
    p.add_argument("folder", nargs="?", default=".")
    p = sub.add_parser("gui", help="open the browser interface")
    p.add_argument("board", nargs="?", help="board or project file to open")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--no-browser", action="store_true")


def _cmd_info(a):
    from .layout import read_layout
    from .project import power_net_candidates
    lay = read_layout(a.board)
    print(lay.summary())
    cand = power_net_candidates(lay)
    if cand:
        print("likely power rails: " + ", ".join(cand))
    if a.nets:
        st = lay.net_stats()
        print(f"{'net':<28}{'pads':>6}{'vias':>6}{'tracks':>8}{'length':>10}  layers")
        for n in sorted(st):
            s = st[n]
            print(f"{n:<28}{s['pads']:>6}{s['vias']:>6}{s['tracks']:>8}{s['length'] * 1e3:>8.1f}mm  "
                  f"{', '.join(sorted(s['layers']))}")
    for w in lay.warnings:
        print(f"warning: {w}")
    return 0


def _cmd_convert(a):
    from .layout import read_layout, write_layout
    lay = read_layout(a.board)
    write_layout(lay, a.out)
    print(f"wrote {a.out}")
    return 0


def _cmd_init(a):
    from .project import starter_project
    out = a.out or os.path.splitext(a.board)[0] + ".fempcb.json"
    proj = starter_project(a.board)
    proj["board"] = os.path.relpath(os.path.abspath(a.board), os.path.dirname(os.path.abspath(out)))
    with open(out, "w") as fh:
        json.dump(proj, fh, indent=2)
    print(f"wrote {out}")
    print(f"  {len(proj['rails'])} rails guessed: " + ", ".join(r["net"] for r in proj["rails"]))
    if proj.get("note"):
        print(f"  {proj['note']}")
    print("  the voltages, currents and powers are placeholders: edit them, then\n"
          f"  fempcb run {out}")
    return 0


def _cmd_run(a):
    from .project import run_project
    from .report import write_reports
    starter = False
    if os.path.isdir(a.project) or not a.project.lower().endswith(".json"):
        # a board instead of a project: start from the guesses, as `init` writes them
        stem = a.project.rstrip("/\\") if os.path.isdir(a.project) else os.path.splitext(a.project)[0]
        project = stem + ".fempcb.json"
        if os.path.exists(project):
            print(f"using the project beside the board: {project}", file=sys.stderr)
        else:
            _cmd_init(argparse.Namespace(board=a.project, out=project))
            starter = True
            print("running it as it is: the result shows what the report looks like, not whether the board "
                  "is good", file=sys.stderr)
        a.project = project
    project = a.project
    if a.set or starter:
        from .project import load_project
        project = load_project(a.project)
        if starter:
            project["_starter"] = True               # for this run only, the file is not marked
        for item in a.set or ():
            key, eq, raw = item.partition("=")
            if not eq:
                raise ValueError(f"--set wants KEY=VALUE, got {item!r}")
            try:
                value = json.loads(raw)
            except ValueError:
                value = raw
            node, parts = project, key.split(".")
            while True:
                if isinstance(node, list):
                    try:
                        k, rest = int(parts[0]), parts[1:]
                        node[k]
                    except (ValueError, IndexError):
                        raise ValueError(f"--set {key}: nothing at {parts[0]!r}") from None
                elif isinstance(node, dict):
                    # a key may hold dots itself (a net called +3.3V): the longest one that exists wins
                    n = next((n for n in range(len(parts), 0, -1) if ".".join(parts[:n]) in node), 1)
                    k, rest = ".".join(parts[:n]), parts[n:]
                else:
                    raise ValueError(f"--set {key}: {parts[0]!r} is inside a plain value")
                if not rest:
                    node[k] = value
                    break
                if isinstance(node, dict) and k not in node:
                    node[k] = {}
                child = node[k]
                if k in ("voltages", "decaps") and isinstance(child, dict) \
                        and not any(".".join(rest[:n]) in child for n in range(1, len(rest) + 1)):
                    child[".".join(rest)] = value            # maps by net or part name: the rest is the name
                    break
                node, parts = child, rest
    res = run_project(project, progress=lambda m: print(f"... {m}", file=sys.stderr))
    print(res.summary())
    html_path = None if a.no_report else (a.report or os.path.splitext(a.project)[0] + ".html")
    for f in write_reports(res, html_path, a.json, a.junit):
        print(f"wrote {f}")
    if a.open and html_path:
        import webbrowser
        webbrowser.open("file://" + os.path.abspath(html_path))
    if not res.checks:
        print("fempcb: error: the project asks for no check (no rails, thermal, impedance ... section): "
              "nothing was verified", file=sys.stderr)
        return 2
    return 0 if res.passed else 1


def _cmd_dcdrop(a):
    from .layout import read_layout
    from .pdn import DCAnalysis
    lay = read_layout(a.board)
    an = DCAnalysis(lay, a.net, pitch=a.pitch * MM if a.pitch else None)
    for pads, v in _pairs(a.source, "--source"):
        an.add_source(pads, v)
    for pads, i in _pairs(a.sink, "--sink"):
        an.add_sink(pads, i)
    r = an.solve()
    print(r.summary())
    if a.plot:
        from . import viz
        refs = sorted({p.split(".")[0] for p, _ in _pairs(a.source, "") + _pairs(a.sink, "")})
        with open(a.plot, "wb") as fh:
            fh.write(viz.fig_dc(r, lay, refs))
        print(f"wrote {a.plot}")
    return 0


def _cmd_props(a):
    from .boardthermal import board_properties
    from .layout import read_layout
    lay = read_layout(a.board)
    pr = board_properties(lay, a.pitch * MM if a.pitch else None, k_dielectric=a.k_dielectric)
    print(f"{lay.name or os.path.basename(a.board)}: {pr['area'] * 1e4:.1f} cm2, {pr['thickness'] * 1e3:.2f} mm "
          f"of copper and laminate, raster {pr['pitch'] * 1e3:.2f} mm")
    print(f"{'layer':<16}{'thickness':>12}{'copper':>9}{'k in plane':>13}")
    for q in pr["layers"]:
        cov = f"{100 * q['coverage']:.0f} %" if q["kind"] == "copper" else ""
        print(f"{q['name'][:15]:<16}{q['thickness'] * 1e6:>9.0f} um{cov:>9}{q['k_inplane']:>9.1f} W/mK")
    print(f"whole board, in the plane:   {pr['k_inplane']:.1f} W/mK")
    print(f"whole board, through it:     {pr['k_through']:.2f} W/mK "
          f"({pr['k_through_no_vias']:.2f} without the {100 * pr['via_copper_fraction']:.2f} % of barrel copper)")
    print("copper 390 W/mK, laminate %g W/mK; layers side by side in the plane, in series through the board"
          % a.k_dielectric)
    for w in lay.warnings:
        print(f"warning: {w}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(pr, f, indent=1)
        print(f"wrote {a.json}")


def _cmd_heat(a):
    from .boardthermal import ThermalAnalysis, forced_convection_h
    from .layout import read_layout
    lay = read_layout(a.board)
    h = a.hconv
    if a.airflow:
        x0, y0, x1, y1 = lay.bbox
        h = forced_convection_h(a.airflow, x1 - x0)
        print(f"forced convection at {a.airflow:g} m/s: h = {h:.1f} W/m2/K")
    if not h and not a.emissivity and not a.edge:
        raise ValueError("no convection, no radiation and no cooled edge: the board has no way to lose heat")
    th = ThermalAnalysis(lay, pitch=a.pitch * MM if a.pitch else None, h_top=h, h_bot=h, t_amb=a.tamb,
                         emissivity=a.emissivity)
    for ref, w in _pairs(a.power, "--power"):
        th.set_power(ref, w)
    for side, t in _pairs(a.edge, "--edge"):
        th.add_edge_sink(side, t)
    r = th.solve()
    print(r.summary())
    if a.plot:
        from . import viz
        with open(a.plot, "wb") as fh:
            fh.write(viz.fig_thermal(r, lay))
        print(f"wrote {a.plot}")
    return 0


def _cmd_zscan(a):
    from .layout import read_layout
    from .zscan import ImpedanceScan
    lay = read_layout(a.board)
    r = ImpedanceScan(lay, nets=a.nets).run()
    print(r.summary(a.limit))
    if a.csv:
        with open(a.csv, "w") as fh:
            fh.write("net,length_mm,z0_min,z0_max,z0_mean,z_diff,partner,delay_ps,unreferenced_mm,plane_gap_mm,layers\n")
            for n in sorted(r.nets.values(), key=lambda q: q.net):
                fh.write(f"{n.net},{n.length * 1e3:.3f},{n.z_min:.2f},{n.z_max:.2f},{n.z_mean:.2f},"
                         f"{'' if n.z_diff is None else f'{n.z_diff:.2f}'},{n.partner or ''},"
                         f"{n.delay * 1e12:.1f},{n.unreferenced * 1e3:.3f},{n.gap_length * 1e3:.3f},"
                         f"{' '.join(n.layers)}\n")
        print(f"wrote {a.csv}")
    if a.plot:
        from . import viz
        with open(a.plot, "wb") as fh:
            fh.write(viz.fig_zscan(r, lay, a.target))
        print(f"wrote {a.plot}")
    return 0


def _no_match(lay, pats):
    """Say so when a net pattern of the command line names nothing on the board."""
    from .match import fnmatchcase
    for p in ([pats] if isinstance(pats, str) else pats or []):
        if not any(fnmatchcase(n, p) for n in lay.nets):
            print(f"warning: no net of the board matches {p!r}", file=sys.stderr)


def _cmd_xtalk(a):
    from .layout import read_layout
    from .xtalk import CrosstalkScan
    lay = read_layout(a.board)
    _no_match(lay, a.nets)
    r = CrosstalkScan(lay, nets=a.nets, rise_time=a.rise * 1e-12, max_gap=a.max_gap * 1e-3).run()
    print(r.summary(a.limit))
    return 0


def _cmd_match(a):
    from .layout import read_layout
    from .match import match_groups
    g = match_groups(read_layout(a.board), [{"nets": a.nets, "max_skew": a.max_skew * 1e-12
                                             if a.max_skew is not None else None}])[0]
    print(g.summary())
    return 1 if g.max_skew is not None and g.spread > g.max_skew else 0


def _cmd_retvia(a):
    from .layout import read_layout
    from .returnvia import return_vias
    lay = read_layout(a.board)
    _no_match(lay, a.nets)
    r = return_vias(lay, a.nets)
    print(r.summary(a.limit))
    return 1 if any(v.kind == "stitch" and (v.distance is None or v.distance > a.max * 1e-3) for v in r.vias) else 0


def _cmd_clearance(a):
    from .clearance import check_clearance
    from .layout import read_layout
    volts = {}
    for q in a.net:
        name, _, v = q.rpartition("=")
        if not name:
            raise ValueError(f"--net wants NAME=VOLTS, got {q!r}")
        volts[name] = float(v)
    r = check_clearance(read_layout(a.board), volts, a.others, "uncoated" if a.uncoated else "coated",
                        a.min * 1e-3 if a.min is not None else None)
    print(r.summary(a.limit))
    return 1 if any(s.margin < 0 for s in r.spacings) else 0


def _cmd_pdnz(a):
    from .layout import read_layout
    from .planepair import plane_pair, port_at
    lay = read_layout(a.board)
    cav = plane_pair(lay, a.net, a.ground, default_esr=a.esr * 1e-3, default_esl=a.esl * 1e-9 if a.esl is not None else None)
    for port in a.port:
        port_at(cav, lay, port)
    r = cav.solve(np.logspace(np.log10(a.fmin), np.log10(a.fmax), 200))
    print(r.summary())
    if a.plot:
        from . import viz
        with open(a.plot, "wb") as fh:
            fh.write(viz.fig_pdn(r, a.target * 1e-3 if a.target else None))
        print(f"wrote {a.plot}")
    return 0


def _cmd_netsp(a):
    from .layout import read_layout
    from .netline import net_sparams, pair_sparams
    lay = read_layout(a.board)
    freqs = np.linspace(a.fmax / a.points, a.fmax, a.points)
    if a.partner:
        r = pair_sparams(lay, a.net, a.partner, a.start, a.end, freqs, z_ref=a.zref or 100.0)
    else:
        r = net_sparams(lay, a.net, a.start, a.end, freqs, z_ref=a.zref or 50.0)
    print(r.summary())
    if a.bitrate:
        from .eye import eye_diagram

        def s21(f):
            q = (pair_sparams(lay, a.net, a.partner, a.start, a.end, f, z_ref=r.z_ref) if a.partner else
                 net_sparams(lay, a.net, a.start, a.end, f, z_ref=r.z_ref))
            return q.s[:, 1, 0]
        e = eye_diagram(s21, a.bitrate * 1e9, a.rise * 1e-12 if a.rise else None, delay_hint=r.delay)
        print("  " + e.summary())
        if a.eye:
            from . import viz
            with open(a.eye, "wb") as fh:
                fh.write(viz.fig_eye(e, a.net))
            print(f"wrote {a.eye}")
    if a.out:
        write_touchstone(a.out, freqs, r.s, r.z_ref)
        print(f"wrote {a.out}")
    if a.plot:
        from . import viz
        with open(a.plot, "wb") as fh:
            fh.write(viz.fig_channel(r))
        print(f"wrote {a.plot}")
    return 0


def _cmd_synth(a):
    from .design import impedance_on_layer, reference_layers, tolerance_analysis, width_for_impedance
    from .layout import read_layout
    lay = read_layout(a.board)
    if a.zdiff is not None and a.gap is None:
        raise ValueError("--zdiff needs --gap")
    gap = a.gap * MM if a.zdiff is not None else None
    target = a.zdiff if a.zdiff is not None else a.z0
    up, down = reference_layers(lay, a.layer)
    print(f"{a.layer}: reference planes assumed on {' and '.join(r for r in (up, down) if r)}")
    if a.width:
        w = a.width * MM
        z = impedance_on_layer(lay, a.layer, w, gap)
    else:
        w, z = width_for_impedance(lay, a.layer, target, gap)
    kind = "Zdiff" if gap is not None else "Z0"
    print(f"width {w / MM:.4f} mm ({w / 25.4e-6:.2f} mil)" + (f", gap {a.gap:g} mm" if gap else "")
          + f": {kind} = {z:.2f} ohm")
    if a.tolerance:
        print(tolerance_analysis(lay, a.layer, w, gap, target=target, tolerance_percent=a.tol_percent).summary())
    return 0


def _cmd_compare(a):
    from .report import compare_results
    with open(a.old) as fh:
        old = json.load(fh)
    with open(a.new) as fh:
        new = json.load(fh)
    for name, d in ((a.old, old), (a.new, new)):
        if not isinstance(d, dict) or "checks" not in d:
            raise ValueError(f"{name} is not a result file (write one with: fempcb run project --json out.json)")
    text, worse = compare_results(old, new, a.threshold / 100.0)
    print(text)
    return 1 if worse else 0


def _cmd_demo(a):
    import shutil
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(a.folder, exist_ok=True)
    for name in ("demo_board.hyp", "demo.fempcb.json"):
        shutil.copyfile(os.path.join(src, name), os.path.join(a.folder, name))
    proj = os.path.join(a.folder, "demo.fempcb.json")
    print(f"wrote demo_board.hyp and demo.fempcb.json to {a.folder}\ntry:  fempcb run {proj} --open")
    return 0


def _cmd_gui(a):
    from .gui import serve
    return serve(a.board, port=a.port, open_browser=not a.no_browser)


_LAYOUT_CMDS = {"info": _cmd_info, "convert": _cmd_convert, "init": _cmd_init, "run": _cmd_run,
                "dcdrop": _cmd_dcdrop, "heat": _cmd_heat, "props": _cmd_props, "zscan": _cmd_zscan, "gui": _cmd_gui, "pdnz": _cmd_pdnz, "xtalk": _cmd_xtalk, "match": _cmd_match, "clearance": _cmd_clearance, "retvia": _cmd_retvia,
                "synth": _cmd_synth, "demo": _cmd_demo, "compare": _cmd_compare, "netsp": _cmd_netsp}


_MAY_BE_NEGATIVE = {"tamb", "ambient", "others", "x", "y", "threshold"}
_NOT_ZERO = {"pitch", "rise", "bitrate", "fmin", "fmax", "er", "w", "h", "b", "f", "z0", "zdiff", "gap", "points"}


def main(argv=None):
    """Run the program; every error ends in one line and exit code 2."""
    try:
        return _main(argv)
    except (KeyError, ValueError, OSError) as exc:
        msg = f"{exc.args[0]!r} is missing" if isinstance(exc, KeyError) and exc.args and \
            " " not in str(exc.args[0]) else (exc.args[0] if isinstance(exc, KeyError) and exc.args else exc)
        print(f"fempcb: error: {msg}", file=sys.stderr)
    except KeyboardInterrupt:
        print("fempcb: stopped", file=sys.stderr)
    except Exception as exc:                                 # a bug or an input nobody thought of
        if os.environ.get("FEMPCB_DEBUG"):
            raise
        print(f"fempcb: error: {type(exc).__name__}: {exc}\n"
              "  (this input was not expected; set FEMPCB_DEBUG=1 for the traceback and please report it)",
              file=sys.stderr)
    return 2


def _main(argv=None):
    ap = argparse.ArgumentParser(prog="fempcb", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=_version())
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
    _layout_parsers(sub)
    a = ap.parse_args(argv)
    for key, v in vars(a).items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if v != v or v in (float("inf"), float("-inf")):
            ap.error(f"--{key.replace('_', '-')} must be a number")
        if v < 0 and key not in _MAY_BE_NEGATIVE:
            ap.error(f"--{key.replace('_', '-')} must not be negative")
        if v == 0 and key in _NOT_ZERO:
            ap.error(f"--{key.replace('_', '-')} must be above zero")
    if a.cmd == "gui" and not 1 <= getattr(a, "port", 1) <= 65535:
        ap.error("--port must be between 1 and 65535")
    if a.cmd in _LAYOUT_CMDS:
        try:
            return _LAYOUT_CMDS[a.cmd](a)
        except (KeyError, ValueError, FileNotFoundError) as exc:
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
            print(f"fempcb: error: {msg}", file=sys.stderr)
            return 2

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
