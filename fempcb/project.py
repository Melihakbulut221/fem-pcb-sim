"""Project files: one JSON that names a board, its rails, heat sources and
impedance targets, and one call that runs every analysis and checks the
results against limits.

Minimal project::

    {
      "board": "my_board.kicad_pcb",
      "rails": [
        {"net": "+3V3",
         "sources": [{"pads": "U3.2", "voltage": 3.3}],
         "sinks":   [{"pads": "U1", "current": 1.2}]}
      ]
    }

Everything else is optional; see :data:`DEFAULT_LIMITS` and
``fempcb init`` for a commented starting point.  Lengths are millimetres,
temperatures degrees Celsius.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np

from .boardthermal import ThermalAnalysis, forced_convection_h, solve_board_electrothermal
from .layout import read_layout
from .pdn import DCAnalysis
from .zscan import ImpedanceScan

MM = 1e-3

#: Limits applied when the project does not give its own.  The first three
#: are the usual first-pass numbers quoted for DC-drop sign-off.
DEFAULT_LIMITS = {
    "drop_percent": 5.0,            # worst sink voltage drop, % of the source
    "drop_mv": None,                # same in millivolts (optional)
    "current_density_a_mm2": 15.0,  # copper current density, 1 mm average
    "via_current_a": 1.0,           # current in a single via barrel
    "board_temp_c": 110.0,          # hottest spot of the laminate
    "junction_temp_c": 125.0,       # components without their own limit
    "impedance_tolerance_percent": 10.0,
    "max_unreferenced_mm": 2.0,     # track length without a plane, per net
    "max_plane_gap_mm": 0.0,        # track length over a split, per net
}

_POWER_NAME = re.compile(r"^(\+?\d+V\d*|\+\d.*|V(CC|DD|IN|OUT|BUS|BAT|SYS|M|S)\w*|VREF\w*|PWR\w*|.*_PWR|P\d+V\d*)$",
                         re.I)
_GROUND_NAME = re.compile(r"^(GND\w*|AGND|DGND|PGND|VSS\w*|EARTH|CHASSIS|0V)$", re.I)


@dataclass
class Check:
    group: str          # "rail VIN", "thermal", "impedance"
    name: str
    value: float
    limit: float
    unit: str
    status: str         # pass, fail, warn, info
    detail: str = ""
    at: tuple = None    # (x, y, layer or None) in metres where the check has a place on the board
    bound: str = "max"  # "max": the value may not go over the limit; "min": not under it

    def as_dict(self):
        d = {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
             for k, v in self.__dict__.items() if k != "at"}
        if self.at is not None:
            d["at"] = {"x_mm": float(self.at[0]) / MM, "y_mm": float(self.at[1]) / MM, "layer": self.at[2]}
        return d


@dataclass
class ProjectResult:
    name: str
    board_file: str
    layout: object = field(repr=False)
    project: dict = field(repr=False)
    dc: dict = field(default_factory=dict, repr=False)       # net -> DCNetResult
    thermal: object = field(default=None, repr=False)
    transient: object = field(default=None, repr=False)
    zscan: object = field(default=None, repr=False)
    pdn: dict = field(default_factory=dict, repr=False)      # net -> (PlaneZResult, spec)
    channels: list = field(default_factory=list, repr=False)  # (NetPathResult, spec)
    tolerance: dict = field(default_factory=dict, repr=False)  # net -> ToleranceResult
    crosstalk: object = field(default=None, repr=False)      # CrosstalkResult
    timing: list = field(default_factory=list, repr=False)   # GroupResult
    clearance: object = field(default=None, repr=False)      # ClearanceResult
    return_vias: object = field(default=None, repr=False)    # ReturnViaResult
    cooling: float = None                                    # air speed (m/s) that would meet the thermal limits
    checks: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    iterations: int = 0

    @property
    def failed(self):
        return [c for c in self.checks if c.status == "fail"]

    @property
    def passed(self):
        return not self.failed

    def summary(self):
        n = {s: sum(c.status == s for c in self.checks) for s in ("pass", "fail", "info", "warn")}
        out = [f"{self.name}: {'PASS' if self.passed else 'FAIL'} "
               f"({n['pass']} of {n['pass'] + n['fail']} limits met"
               + (f", {n['info']} values without a limit" if n["info"] else "")
               + (f", {n['warn']} not evaluated" if n["warn"] else "") + ")"]
        group = None
        for c in self.checks:
            if c.group != group:
                group = c.group
                out.append(f"  {group}")
            lim = "" if c.limit is None else f" ({'at least' if c.bound == 'min' else 'limit'} {c.limit:g} {c.unit})"
            val = "n/a" if c.value is None or not np.isfinite(c.value) else f"{c.value:.4g} {c.unit}"
            out.append(f"    [{c.status.upper():4}] {c.name}: {val}{lim}"
                       + (f" - {c.detail}" if c.detail else ""))
        out += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(out)

    def _inputs(self):
        """What the run was told, in short: `compare` uses it to say that two runs differ in more than the board."""
        proj = self.project or {}
        tp = proj.get("thermal") if isinstance(proj.get("thermal"), dict) else {}
        out = {"board_file": os.path.basename(str(self.board_file)), "limits": _limits(proj)}
        for r in proj.get("rails") or []:
            out[f"load current of {r.get('net')} (A)"] = round(sum(s.get("current", 0) for s in r.get("sinks") or []), 6)
        if tp:
            out["ambient_c"] = tp.get("ambient_c", 25.0)
            out["dissipation_w"] = round(sum(c.get("power_w", 0) for c in tp.get("components") or []), 6)
            for k in ("h_top", "h_bot", "airflow_m_s", "emissivity"):
                if k in tp:
                    out[k] = tp[k]
        return out

    def to_dict(self):
        lay = self.layout
        from . import __version__
        d = {"name": self.name, "board": self.board_file, "passed": self.passed, "fempcb_version": __version__,
             "date": time.strftime("%Y-%m-%d %H:%M"), "inputs": self._inputs(),
             "checks": [c.as_dict() for c in self.checks], "warnings": list(self.warnings),
             "timings_s": {k: round(v, 3) for k, v in self.timings.items()},
             "layout": {"copper_layers": lay.copper_layers, "thickness_mm": lay.thickness / MM,
                        "nets": len(lay.nets), "tracks": len(lay.tracks), "vias": len(lay.vias),
                        "components": len(lay.components)},
             "rails": {}, "thermal": None, "impedance": None, "plane_impedance": {}, "tolerance": {}}
        for net, (r, spec) in self.pdn.items():
            d["plane_impedance"][net] = {
                "layers": list(r.layers), "separation_um": r.separation * 1e6, "eps_r": r.eps_r,
                "area_cm2": r.area * 1e4, "plane_capacitance_nf": r.c_plane * 1e9,
                "decaps": [{"ref": c.name, "c_f": c.c, "esr_ohm": c.esr, "esl_h": c.esl, "mounting": c.mount}
                           for c in r.decaps],
                "frequency_hz": [float(f) for f in r.freqs],
                "z_ohm": {k: [float(abs(v)) for v in z] for k, z in r.z.items()},
                "anti_resonances": {k: [{"f_hz": f, "z_ohm": z} for f, z in r.resonances(k)] for k in r.z},
                "suggested_capacitors": {k: {"add": [{"c_f": c, "count": n} for c, n in sg.added],
                                             "z_after_ohm": sg.z_after, "meets_target": sg.met,
                                             "loop_inductance_h": sg.esl}
                                         for k, sg in r.suggested.items()}}
        d["channels"] = [{"net": r.net, "partner": r.partner, "z_ref_ohm": r.z_ref,
                          "skew_ps": r.skew * 1e12 if r.partner else None,
                          "eye": None if r.eye is None else {"bitrate_bps": r.eye.bitrate,
                                                             "rise_time_ps": r.eye.rise_time * 1e12,
                                                             "height_percent": 100 * r.eye.height,
                                                             "width_ui": r.eye.width},
                          "from": r.start, "to": r.end, "length_mm": r.length / MM,
                          "delay_ps": r.delay * 1e12, "frequency_hz": [float(f) for f in r.freqs],
                          "insertion_loss_db": [float(v) for v in r.insertion_loss_db()],
                          "return_loss_db": [float(v) for v in r.return_loss_db()],
                          "via_stubs": [{"x_mm": q.x / MM, "y_mm": q.y / MM, "length_mm": q.length / MM,
                                         "resonance_hz": q.resonance} for q in r.stubs],
                          "sections": [{"kind": q.kind, "layer": q.layer, "length_mm": q.length / MM,
                                        "z0": None if not np.isfinite(q.z0) else q.z0} for q in r.sections]}
                         for r, _ in self.channels]
        if self.crosstalk is not None:
            d["crosstalk"] = {"rise_time_ps": self.crosstalk.rise_time * 1e12,
                              "couplings": [{"victim": c.victim, "aggressor": c.aggressor, "layer": c.layer,
                                             "length_mm": c.length / MM, "gap_mm": c.gap / MM,
                                             "k_backward": c.k_next, "near_end_percent": 100 * c.next,
                                             "far_end_percent": 100 * c.fext, "x_mm": c.x / MM, "y_mm": c.y / MM}
                                            for c in self.crosstalk.couplings[:200]]}
        if self.return_vias is not None:
            d["return_vias"] = [{"net": v.net, "x_mm": v.x / MM, "y_mm": v.y / MM, "from": v.layer_a,
                                 "to": v.layer_b, "plane_from": v.plane_a, "plane_to": v.plane_b,
                                 "plane_net_from": v.net_a, "plane_net_to": v.net_b, "kind": v.kind,
                                 "distance_mm": None if v.distance is None else v.distance / MM}
                                for v in self.return_vias.vias[:500]]
        if self.clearance is not None:
            d["clearance"] = [{"net_a": s.net_a, "net_b": s.net_b, "volts": s.volts, "layer": s.layer,
                               "distance_mm": s.distance / MM, "required_mm": s.required / MM,
                               "x_mm": s.x / MM, "y_mm": s.y / MM} for s in self.clearance.spacings[:200]]
        if self.timing:
            d["timing"] = [{"name": g.name, "spread_ps": g.spread * 1e12,
                            "nets": [{"net": n.net, "length_mm": n.length / MM, "vias": n.vias,
                                      "delay_ps": n.delay * 1e12, "behind_ps": n.behind * 1e12 + 0.0,
                                      "add_length_mm": n.add_length / MM} for n in g.nets]}
                           for g in self.timing]
        for net, t in self.tolerance.items():
            d["tolerance"][net] = {"layer": t.layer, "width_um": t.width * 1e6,
                                   "gap_um": None if t.gap is None else t.gap * 1e6,
                                   "nominal": t.nominal, "mean": t.mean, "sigma": t.sigma,
                                   "low_3sigma": t.p_low, "high_3sigma": t.p_high, "target": t.target,
                                   "yield": t.yield_fraction, "sensitivity_ohm": t.sensitivity}
        for net, r in self.dc.items():
            x = r.j_max_location()
            d["rails"][net] = {
                "net": r.net, "return_of": r.return_of,
                "source_voltage_v": r.source_voltage, "source_current_a": r.source_current,
                "sinks": {k: {"current_a": r.sink_current[k], "voltage_mean_v": v[0],
                              "voltage_min_v": v[1], "drop_mv": (r.v_max - v[1]) * 1e3}
                          for k, v in r.sink_voltage.items()},
                "copper_loss_w": r.power, "via_loss_w": r.power_vias,
                "current_density_max_a_mm2": r.j_max * 1e-6,
                "current_density_max_at": {"layer": x[1], "x_mm": float(x[2]) / MM, "y_mm": float(x[3]) / MM},
                "via_current_max_a": r.via_max,
                "busiest_vias": [{"x_mm": v.x / MM, "y_mm": v.y / MM, "current_a": v.current,
                                  "drill_mm": v.drill / MM, "kind": v.kind, "name": v.name}
                                 for v in r.vias[:10]],
                "warnings": list(r.warnings)}
        if self.thermal is not None:
            t = self.thermal
            d["thermal"] = {
                "t_max_c": t.t_max, "t_min_c": t.t_min, "ambient_c": t.t_amb,
                "power_in_w": t.power_in, "power_convected_w": t.power_convected,
                "power_radiated_w": t.power_radiated, "power_to_chassis_w": t.power_to_sinks,
                "electrothermal_iterations": self.iterations,
                "board_as_block": getattr(self, "board_props", None),
                "components": [{"ref": c.ref, "power_w": c.power, "board_c": c.board, "case_c": c.case,
                                "junction_c": c.junction, "limit_c": c.limit} for c in t.components],
                "warnings": list(t.warnings)}
            if self.transient is not None:
                d["thermal"]["transient"] = dict(self.transient.history,
                                                 time_to_90_percent_s=self.transient.time_to(0.9))
        if self.zscan is not None:
            def num(v):
                return None if v is None or not np.isfinite(v) else float(v)
            d["impedance"] = {
                "cross_sections_solved": self.zscan.solved,
                "nets": {n.net: {"length_mm": n.length / MM, "z0_min": num(n.z_min), "z0_max": num(n.z_max),
                                 "z0_mean": num(n.z_mean), "z_diff": num(n.z_diff), "partner": n.partner,
                                 "delay_ps": n.delay * 1e12, "unreferenced_mm": n.unreferenced / MM,
                                 "plane_gap_mm": n.gap_length / MM, "layers": n.layers,
                                 "widths_mm": [w / MM for w in n.widths]}
                         for n in self.zscan.nets.values()}}
        if getattr(self.layout, "y_down", False):            # places as the layout file counts them
            def flip(node):
                if isinstance(node, dict):
                    if isinstance(node.get("y_mm"), (int, float)):
                        node["y_mm"] = -node["y_mm"]
                    for v in node.values():
                        flip(v)
                elif isinstance(node, list):
                    for v in node:
                        flip(v)
            flip(d)
        return d


# ---------------------------------------------------------------------- run
def load_project(path):
    with open(path) as fh:
        proj = json.load(fh)
    proj.setdefault("_dir", os.path.dirname(os.path.abspath(path)))
    proj.setdefault("_file", os.path.basename(str(path)))
    return proj


def apply_stackup(layout, spec):
    """Replace or adjust the stackup of a layout from the project.

    A list is a whole stackup from top to bottom: ``{"copper_um": 35}`` for
    each copper layer of the board in turn (they keep their names) and
    ``{"dielectric_um": 110, "eps_r": 4.1, "tand": 0.018}`` between them.
    A dict adjusts what the file gave: ``copper_um`` (one number, or a map by
    layer name), ``eps_r``, ``tand`` for every dielectric, and
    ``board_thickness_mm``, which scales the dielectrics to that total.
    """
    from .layout import StackLayer
    names = layout.copper_layers
    if isinstance(spec, list):
        cu = [q for q in spec if "copper_um" in q]
        if len(cu) != len(names):
            raise ValueError(f"the stackup of the project has {len(cu)} copper layers, the board has {len(names)}")
        out, k = [], 0
        for q in spec:
            if "copper_um" in q:
                out.append(StackLayer(names[k], "copper", float(q["copper_um"]) * 1e-6))
                k += 1
            elif "dielectric_um" in q:
                if not out or k == len(names):
                    raise ValueError("a dielectric of the project's stackup is not between two copper layers")
                out.append(StackLayer(q.get("name", f"dielectric {k}"), "dielectric", float(q["dielectric_um"]) * 1e-6,
                                      float(q.get("eps_r", 4.3)), float(q.get("tand", 0.02)), q.get("material", "")))
            else:
                raise ValueError("a stackup entry needs copper_um or dielectric_um")
        for a, b in zip(out[:-1], out[1:]):
            if a.kind == b.kind == "copper":
                raise ValueError(f"no dielectric between {a.name} and {b.name} in the project's stackup")
        layout.stackup = out
        return
    cu = spec.get("copper_um")
    for l in layout.stackup:
        if l.kind == "copper" and cu is not None:
            v = cu.get(l.name) if isinstance(cu, dict) else cu
            if v is not None:
                l.thickness = float(v) * 1e-6
        elif l.kind == "dielectric":
            if spec.get("eps_r") is not None:
                l.eps_r = float(spec["eps_r"])
            if spec.get("tand") is not None:
                l.tand = float(spec["tand"])
    if spec.get("board_thickness_mm") is not None:
        diel = [l for l in layout.stackup if l.kind == "dielectric"]
        rest = sum(l.thickness for l in layout.stackup if l.kind == "copper")
        want = float(spec["board_thickness_mm"]) * MM - rest
        have = sum(l.thickness for l in diel)
        if want <= 0 or have <= 0:
            raise ValueError("board_thickness_mm is thinner than the copper of the board")
        for l in diel:
            l.thickness *= want / have


def _limits(proj, local=None):
    lim = dict(DEFAULT_LIMITS)
    lim.update(proj.get("limits") or {})
    lim.update(local or {})
    return lim


def _check(checks, group, name, value, limit, unit, detail="", lower=False):
    if limit is None:
        status = "info"
    elif value is None or not np.isfinite(value):
        status = "warn"
    else:
        slack = 1e-9 * max(abs(limit), 1e-12)                # a value exactly at its limit meets it
        status = "pass" if (value >= limit - slack if lower else value <= limit + slack) else "fail"
    checks.append(Check(group, name, None if value is None else float(value), limit, unit, status, detail,
                        bound="min" if lower else "max"))
    return status


def _with_returns(rails, layout, warnings):
    """The rails of a project, each followed by its ground return when it
    asks for one with ``"return": "GND"`` (or ``true`` for the board's ground
    net).  The return is solved on the ground net with the roles swapped: the
    ground pads of the loads feed the current in, those of the source part
    are the 0 V reference."""
    from .planepair import ground_net
    out = []
    for rail in rails:
        out.append(rail)
        ret = rail.get("return")
        if not ret:
            continue
        gnd = ret if isinstance(ret, str) else ground_net(layout)
        label = f"{gnd} (return of {rail['net']})"

        def gpads(spec):
            ref = spec.split(".")[0]
            try:
                layout.find_pads(ref, gnd)
            except KeyError:
                return None
            return ref
        sources, sinks = [], []
        for s in rail.get("sources") or []:
            ref = gpads(s["pads"])
            if ref and ref not in [q["pads"] for q in sources]:
                sources.append({"pads": ref, "voltage": 0.0, "name": s.get("name") or ref})
        for s in rail.get("sinks") or []:
            ref = gpads(s["pads"])
            if ref:
                sinks.append({"pads": ref, "current": s["current"], "name": s.get("name") or s["pads"]})
            else:
                warnings.append(f"{label}: {s['pads'].split('.')[0]} has no pad on {gnd}, its return is left out")
        if not sources or not sinks:
            warnings.append(f"{label}: not run, the source or the loads have no pad on {gnd}")
            continue
        out.append({"net": gnd, "_label": label, "_return_of": rail["net"],
                    "_nominal": max(s["voltage"] for s in rail["sources"]),
                    "sources": sources, "sinks": sinks, "limits": rail.get("limits"),
                    "plating_um": rail.get("plating_um", 25.0),
                    **({"copper_temp_c": rail["copper_temp_c"]} if "copper_temp_c" in rail else {})})
    return out


def _place(checks, x, y, layer=None):
    """Pin the last check to a place on the board."""
    checks[-1].at = (float(x), float(y), layer)


def _pads_centre(layout, spec, net=None):
    try:
        pads = layout.find_pads(spec, net)
    except KeyError:
        return None
    return float(np.mean([p.x for p in pads])), float(np.mean([p.y for p in pads]))


def _stackup_entries(layout):
    """The stackup of a layout as a project writes it."""
    return [{"copper_um": round(l.thickness * 1e6, 1)} if l.kind == "copper" else
            {"dielectric_um": round(l.thickness * 1e6, 1), "eps_r": l.eps_r, "tand": l.tand}
            for l in layout.stackup if l.kind in ("copper", "dielectric")]


def run_project(proj, layout=None, progress=None):
    """Run every analysis of a project (a dict or the path of a JSON file)."""
    if isinstance(proj, (str, os.PathLike)):
        proj = load_project(proj)
    say = progress or (lambda msg: None)
    from .validate import validate_project
    validate_project(proj)
    base = proj.get("_dir", ".")
    board_file = proj["board"] if os.path.isabs(proj["board"]) else os.path.join(base, proj["board"])
    t0 = time.time()
    if layout is None:
        say(f"reading {os.path.basename(board_file)}")
        layout = read_layout(board_file)
    res = ProjectResult(proj.get("name") or layout.name or os.path.basename(board_file),
                        board_file, layout, proj)
    res.warnings += list(layout.warnings)
    ys = -1.0 if getattr(layout, "y_down", False) else 1.0    # y as the layout file counts it
    if proj.get("stackup"):
        guessed = any("no stackup" in w for w in res.warnings) and proj["stackup"] == _stackup_entries(layout)
        apply_stackup(layout, proj["stackup"])
        res.warnings = [w for w in res.warnings if "no stackup" not in w and "permittivity" not in w]
        if guessed:
            res.warnings.insert(0, "the board file has no stackup and the project still holds the guess written "
                                   "by `fempcb init` (evenly spaced FR-4): put the real thicknesses under "
                                   "\"stackup\", every number here depends on them")
    if proj.get("_starter"):
        res.warnings.insert(0, "the inputs are the starter guesses (which pins feed and load each rail, the "
                               "currents, the powers, the limits): this shows what a report looks like, "
                               "not whether the board is good")
    res.timings["read"] = time.time() - t0
    pitch = proj.get("pitch_mm")
    pitch = pitch * MM if pitch else None

    # ---- rails
    t0 = time.time()
    analyses = []
    for rail in _with_returns(proj.get("rails") or [], layout, res.warnings):
        a = DCAnalysis(layout, rail["net"], pitch=pitch,
                       plating=rail.get("plating_um", 25.0) * 1e-6,
                       temperature=rail.get("copper_temp_c", proj.get("copper_temp_c", 20.0)))
        for s in rail.get("sources") or []:
            a.add_source(s["pads"], s["voltage"], s.get("r_series", 0.0), s.get("name"))
        for s in rail.get("sinks") or []:
            a.add_sink(s["pads"], s["current"], s.get("name"))
        if not a.sources or not a.sinks:
            raise ValueError(f"rail {rail['net']!r} needs at least one source and one sink")
        analyses.append((rail, a))

    # ---- thermal set-up
    th = None
    tp = proj.get("thermal")
    if tp:
        h_top = tp.get("h_top", 10.0)
        h_bot = tp.get("h_bot", h_top)
        if tp.get("airflow_m_s"):
            x0, y0, x1, y1 = layout.bbox
            h_top = h_bot = forced_convection_h(tp["airflow_m_s"], max(x1 - x0, 1e-3))
        tpitch = tp.get("pitch_mm")
        th = ThermalAnalysis(layout, pitch=tpitch * MM if tpitch else None, h_top=h_top, h_bot=h_bot,
                             t_amb=tp.get("ambient_c", 25.0), emissivity=tp.get("emissivity", 0.9),
                             k_dielectric=tp.get("k_dielectric", 0.3))
        lim = _limits(proj)
        for c in tp.get("components") or []:
            th.set_power(c["ref"], c["power_w"], c.get("theta_jb"), c.get("theta_jc"),
                         c.get("limit_c", lim["junction_temp_c"]), c.get("theta_sa"))
        for e in tp.get("edge_sinks") or []:
            th.add_edge_sink(e["side"], e["temperature_c"], e.get("r_per_length", 0.0))
        for m in tp.get("mounts") or []:
            th.add_mount(m["x_mm"] * MM, ys * m["y_mm"] * MM, m["temperature_c"],
                         m.get("resistance", 1.0), m.get("radius_mm", 3.0) * MM)

    couple = bool(th and analyses and (tp.get("couple_joule", True)))
    if couple:
        say("solving DC drop and temperature together")
        dcs, rt, res.iterations = solve_board_electrothermal([a for _, a in analyses], th)
        res.thermal = rt
    else:
        dcs = []
        for rail, a in analyses:
            say(f"solving DC drop of {rail['net']}")
            dcs.append(a.solve())
        if th:
            say("solving temperature")
            res.thermal = th.solve()
            res.iterations = 1
    if res.thermal is not None:
        from .boardthermal import board_properties
        try:
            res.board_props = board_properties(layout, th.pitch, k_dielectric=tp.get("k_dielectric", 0.3))
        except ValueError:
            res.board_props = None
    res.timings["dc+thermal"] = time.time() - t0

    for (rail, a), r in zip(analyses, dcs):
        label = rail.get("_label", rail["net"])
        res.dc[label] = r
        r.refs = sorted({q["pads"].split(".")[0] for q in (rail.get("sources") or []) + (rail.get("sinks") or [])})
        r.nominal, r.return_of = rail.get("_nominal"), rail.get("_return_of")
        lim = _limits(proj, rail.get("limits"))
        g = f"rail {label}"
        for name in r.open_sinks:
            res.checks.append(Check(g, f"connection of {name}", None, None, "", "fail",
                                    "no copper path from the source to this load"))
            if name in a.sinks and a.sinks[name][0]:
                _place(res.checks, a.sinks[name][0][0].x, a.sinks[name][0][0].y)
        name, vmin = r.worst_sink
        drop = r.v_max - vmin
        if name is not None and r.return_of:
            # the loop drop is what the load sees: supply side plus ground side
            sup = res.dc[r.return_of]
            loop = {k: (sup.v_max - sup.sink_voltage[k][1]) + (r.v_max - v[1])
                    for k, v in r.sink_voltage.items() if k in sup.sink_voltage}
            res.checks.append(Check(g, f"ground rise at {name}", float(drop * 1e3), None, "mV", "info",
                                    "ground at the load against ground at the source"))
            if loop:
                k = max(loop, key=loop.get)
                _check(res.checks, g, f"supply plus return drop at {k}", 100 * loop[k] / r.v_nom,
                       lim["drop_percent"], "%", f"{loop[k] * 1e3:.1f} mV of {r.v_nom:g} V")
                if lim["drop_mv"] is not None:
                    _check(res.checks, g, f"supply plus return drop at {k}", loop[k] * 1e3, lim["drop_mv"], "mV")
        elif name is not None:
            _check(res.checks, g, f"voltage drop at {name}", 100 * drop / r.v_max, lim["drop_percent"], "%",
                   f"{drop * 1e3:.1f} mV of {r.v_max:g} V")
            if res.checks[-1].status == "fail":
                res.checks[-1].detail += (f"; the path needs {np.ceil(1000 * drop / r.v_max / lim['drop_percent']) / 10:.1f}x "
                                          "less resistance: the voltage map shows where it is lost "
                                          "(a neck, few vias, a long thin pour)")
            if name in a.sinks and a.sinks[name][0]:
                _place(res.checks, a.sinks[name][0][0].x, a.sinks[name][0][0].y)
            if lim["drop_mv"] is not None:
                _check(res.checks, g, f"voltage drop at {name}", drop * 1e3, lim["drop_mv"], "mV")
        jm, layer, x, y = r.j_max_location()
        st = _check(res.checks, g, "current density", jm * 1e-6, lim["current_density_a_mm2"], "A/mm2",
                    f"on {layer} at ({x / MM:.1f}, {ys * y / MM:.1f}) mm")
        if layer is not None:
            _place(res.checks, x, y, layer)
        if st == "fail":
            need = np.ceil(10 * jm * 1e-6 / lim["current_density_a_mm2"]) / 10
            res.checks[-1].detail += (f"; the copper there needs at least {need:.1f}x the cross-section "
                                      "(wider, thicker, or a parallel layer; more where the current "
                                      "crowds into a via, a pad or the mouth of a neck)")
        if r.vias and r.via_max > 1e-6 * max(sum(r.sink_current.values()), 1e-9):   # not numerical dust
            v = r.vias[0]
            st = _check(res.checks, g, "via current", r.via_max, lim["via_current_a"], "A",
                        f"{v.kind} at ({v.x / MM:.1f}, {ys * v.y / MM:.1f}) mm, drill {v.drill / MM:.2f} mm")
            _place(res.checks, v.x, v.y)
            if st == "fail":
                over = [q for q in r.vias if q.current > lim["via_current_a"]]
                # each place on its own, with a fifth in hand: neighbours never share equally
                extra = sum(max(1, int(np.ceil(1.2 * q.current / lim["via_current_a"])) - 1) for q in over)
                res.checks[-1].detail += (f"; {len(over)} barrel{'s' if len(over) > 1 else ''} over the limit, "
                                          f"add about {extra} via{'s' if extra > 1 else ''} beside "
                                          f"{'them' if len(over) > 1 else 'it'} (in proportion to their currents)")
        _check(res.checks, g, "copper loss", r.power, None, "W")
        res.warnings += [f"{label}: {w}" for w in r.warnings]

    if res.thermal is not None:
        lim = _limits(proj, (tp or {}).get("limits"))
        rt = res.thermal
        _check(res.checks, "thermal", "hottest point of the board", rt.t_max, lim["board_temp_c"], "C",
               f"ambient {rt.t_amb:g} C")
        hot = max(rt.temperature, key=lambda l: np.nanmax(rt.temperature[l]))
        i, j = np.unravel_index(int(np.nanargmax(rt.temperature[hot])), rt.temperature[hot].shape)
        _place(res.checks, rt.grid.x0 + i * rt.grid.pitch, rt.grid.y0 + j * rt.grid.pitch, hot)
        for c in sorted(rt.components, key=lambda q: -q.junction):
            bare = c.ref in th.parts and th.parts[c.ref][1] is None
            _check(res.checks, "thermal", f"junction of {c.ref}", c.junction, c.limit, "C",
                   f"{c.power:g} W, board under it {c.board:.1f} C on average"
                   + ("; no theta_jb given, so this is the hottest board point under the part" if bare else ""))
            if c.ref in layout.components:
                _place(res.checks, layout.components[c.ref].x, layout.components[c.ref].y)
        hot_checks = [c for c in res.checks if c.group == "thermal" and c.status == "fail"]
        if hot_checks and tp.get("suggest", True):
            # how much air over the board would bring every temperature under its limit
            say("looking for the air speed that would cool it")
            x0, y0, x1, y1 = layout.bbox
            keep = (th.h_top, th.h_bot)
            speeds = [v for v in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0)
                      if forced_convection_h(v, max(x1 - x0, 1e-3)) > max(keep)]

            def cool(v):                                     # a side that is closed off stays closed
                h = forced_convection_h(v, max(x1 - x0, 1e-3))
                th.h_top, th.h_bot = (h if keep[0] > 0 else 0.0), (h if keep[1] > 0 else 0.0)
                q = th.solve()
                return ((lim["board_temp_c"] is None or q.t_max <= lim["board_temp_c"])
                        and all(c.limit is None or c.junction <= c.limit for c in q.components)), q
            found, lo, hi = None, 0, len(speeds) - 1
            if speeds and cool(speeds[-1])[0]:
                while lo < hi:
                    mid = (lo + hi) // 2
                    if cool(speeds[mid])[0]:
                        hi = mid
                    else:
                        lo = mid + 1
                found = speeds[lo]
            th.h_top, th.h_bot = keep
            res.cooling = found
            sides = "" if min(keep) > 0 else " (on the side that is open to air)"
            hot_checks[0].detail += (f"; about {found:g} m/s of air over the board{sides} would meet every "
                                     "thermal limit" if found else
                                     "; air up to 8 m/s over the bare board would not be enough: "
                                     "it needs a heat sink, a path to the chassis or more copper")
        res.warnings += list(rt.warnings)
        if tp.get("transient_s"):
            say("solving the warm-up")
            th.clear_joule()
            for r in res.dc.values() if couple else ():
                th.add_joule(r)
            tr = th.solve_transient(float(tp["transient_s"]), steps=int(tp.get("transient_steps", 100)))
            res.transient = tr
            t90 = tr.time_to(0.9, final=rt.t_max)       # of the way to the steady value, not to the end of the run
            _check(res.checks, "thermal", "time to 90 % of the warm-up", t90, None, "s",
                   f"board reaches {tr.t_max:.1f} C after {tp['transient_s']:g} s (steady {rt.t_max:.1f} C)"
                   + ("" if t90 is not None else "; 90 % of the steady rise is not reached in that time, "
                      "set a longer transient_s"))
            if lim["board_temp_c"] is not None and rt.t_max > lim["board_temp_c"]:
                h = tr.history
                over = [t for t, y in zip(h["time"], h["board_max"]) if y > lim["board_temp_c"]]
                _check(res.checks, "thermal", "time until the board limit is crossed",
                       over[0] if over else None, None, "s",
                       "" if over else "not crossed within the simulated time")

    # ---- impedance
    zp = proj.get("impedance")
    if zp:
        t0 = time.time()
        targets = zp.get("targets") or []
        pats = None if zp.get("scan_all") else [p for t in targets
                                                for p in ([t["nets"]] if isinstance(t["nets"], str) else t["nets"])]
        if pats is None or pats:
            say("scanning track impedance")
            scan = ImpedanceScan(layout, nets=pats, refine=zp.get("refine", 0.5),
                                 min_length=zp.get("min_length_mm", 0.2) * MM)
            res.zscan = scan.run()
            lim = _limits(proj, zp.get("limits"))
            for t in targets:
                tp_ = [t["nets"]] if isinstance(t["nets"], str) else t["nets"]
                tol = t.get("tolerance_percent", lim["impedance_tolerance_percent"])
                hit = [n for n in res.zscan.nets.values() if any(fnmatch.fnmatchcase(n.net, p) for p in tp_)]
                if not hit:
                    res.checks.append(Check("impedance", f"nets {', '.join(tp_)}", None, None, "ohm", "warn",
                                            "no routed net matches"))
                for n in sorted(hit, key=lambda q: q.net):
                    if t.get("zdiff") is not None:
                        if n.z_diff is None:
                            res.checks.append(Check("impedance", f"{n.net} differential", None, t["zdiff"],
                                                    "ohm", "warn", "no partner track found beside it"))
                        else:
                            dev = 100 * abs(n.z_diff - t["zdiff"]) / t["zdiff"]
                            _check(res.checks, "impedance", f"{n.net} differential, target {t['zdiff']:g} ohm",
                                   dev, tol, "% off", f"Zdiff {n.z_diff:.1f} ohm with {n.partner}")
                    if t.get("z0") is not None:
                        if not np.isfinite(n.z_min):
                            res.checks.append(Check("impedance", f"{n.net}", None, t["z0"], "ohm", "fail",
                                                    "no reference plane anywhere along the net"))
                        else:
                            dev = 100 * max(abs(n.z_min - t["z0"]), abs(n.z_max - t["z0"])) / t["z0"]
                            _check(res.checks, "impedance", f"{n.net}, target {t['z0']:g} ohm", dev, tol, "% off",
                                   f"Z0 {n.z_min:.1f} .. {n.z_max:.1f} ohm over {n.length / MM:.1f} mm")
                            if res.checks[-1].status == "fail" and n.layers:
                                res.checks[-1].detail += (f"; fempcb synth <board> --layer {n.layers[0]} --z0 "
                                                          f"{t['z0']:g} gives the width that meets it")
                    if n.unreferenced > 0:
                        _check(res.checks, "impedance", f"{n.net} length without a reference plane",
                               n.unreferenced / MM, lim["max_unreferenced_mm"], "mm")
                        seg = max((q for q in res.zscan.segments if q.net == n.net and q.kind == "none"),
                                  key=lambda q: q.length, default=None)
                        if seg:
                            _place(res.checks, seg.x, seg.y, seg.layer)
                    if n.gap_length > 0:
                        _check(res.checks, "impedance", f"{n.net} length over a plane gap",
                               n.gap_length / MM, lim["max_plane_gap_mm"], "mm")
                        seg = max((q for q in res.zscan.segments if q.net == n.net and q.gap),
                                  key=lambda q: q.gap_len, default=None)
                        if seg:
                            _place(res.checks, seg.x, seg.y, seg.layer)
            res.warnings += list(res.zscan.warnings)
            for t in targets:                       # manufacturing spread, when asked for
                if t.get("yield_min_percent") is None and not t.get("tolerances"):
                    continue
                from .design import tolerance_analysis
                tp_ = [t["nets"]] if isinstance(t["nets"], str) else t["nets"]
                hit = [n for n in res.zscan.nets.values()
                       if any(fnmatch.fnmatchcase(n.net, p) for p in tp_) and n.geometry]
                want_diff = t.get("zdiff") is not None
                hit = [n for n in hit if (n.geometry[2] is not None) == want_diff]
                if not hit:
                    continue
                n = max(hit, key=lambda q: q.length)
                layer, width, gap, refs = n.geometry
                say(f"tolerance analysis of {n.net}")
                tr = tolerance_analysis(layout, layer, width, gap, refs,
                                        t.get("tolerances") if isinstance(t.get("tolerances"), dict) else None,
                                        target=t.get("zdiff") if want_diff else t.get("z0"),
                                        tolerance_percent=t.get("tolerance_percent",
                                                                lim["impedance_tolerance_percent"]))
                res.tolerance[n.net] = tr
                _check(res.checks, "impedance", f"{n.net} manufacturing yield", 100 * tr.yield_fraction,
                       t.get("yield_min_percent"), "%",
                       f"3-sigma range {tr.p_low:.1f} .. {tr.p_high:.1f} ohm on {layer}", lower=True)
        res.timings["impedance"] = time.time() - t0

    # ---- routed channels
    if proj.get("channels"):
        from .netline import net_sparams, pair_sparams
        t0 = time.time()
        scan = ImpedanceScan(layout, refine=(zp or {}).get("refine", 0.5))
        for spec in proj["channels"]:
            say(f"S-parameters of {spec['net']}")
            f_hi = float(spec.get("f_max_hz", 5e9))
            freqs = np.linspace(f_hi / 200, 2 * f_hi, 400)
            if spec.get("partner"):                 # a differential pair: Sdd, referred to its target
                r = pair_sparams(layout, spec["net"], spec["partner"], spec["from"], spec["to"], freqs,
                                 z_ref=spec.get("z_ref", 100.0), scan=scan,
                                 start_n=spec.get("from_n"), end_n=spec.get("to_n"))
            else:
                r = net_sparams(layout, spec["net"], spec["from"], spec["to"], freqs,
                                z_ref=spec.get("z_ref", 50.0), scan=scan)
            res.channels.append((r, spec))
            g = f"channel {spec['net']}"
            if spec.get("bitrate_gbps"):
                from .eye import eye_diagram

                def s21(f, spec=spec, zr=r.z_ref):
                    if spec.get("partner"):
                        q = pair_sparams(layout, spec["net"], spec["partner"], spec["from"], spec["to"], f, z_ref=zr,
                                         scan=scan, start_n=spec.get("from_n"), end_n=spec.get("to_n"))
                    else:
                        q = net_sparams(layout, spec["net"], spec["from"], spec["to"], f, z_ref=zr, scan=scan)
                    return q.s[:, 1, 0]
                rt = spec.get("rise_time_ps")
                r.eye = eye_diagram(s21, spec["bitrate_gbps"] * 1e9, rt * 1e-12 if rt else None, delay_hint=r.delay)
            band = freqs <= f_hi
            if r.partner:
                _check(res.checks, g, "skew inside the pair", abs(r.skew) * 1e12, spec.get("max_skew_ps"), "ps",
                       f"{spec['net']} is {(r.length - r.length_n) / MM:+.2f} mm against {r.partner}")
            _check(res.checks, g, f"insertion loss up to {f_hi / 1e9:g} GHz", float(r.insertion_loss_db()[band].max()),
                   spec.get("max_insertion_loss_db"), "dB", f"{spec['from']} to {spec['to']}, {r.length / MM:.1f} mm")
            _check(res.checks, g, f"return loss up to {f_hi / 1e9:g} GHz", float(r.return_loss_db()[band].min()),
                   spec.get("min_return_loss_db"), "dB", "", lower=True)
            _check(res.checks, g, "delay", r.delay * 1e12, spec.get("max_delay_ps"), "ps",
                   "of the differential mode between the two ends; the impedance and timing tables give "
                   "each net on its own, over all of its copper" if r.partner else "")
            if r.eye is not None:
                e = r.eye
                _check(res.checks, g, f"eye height at {e.bitrate / 1e9:g} Gbit/s", 100 * e.height,
                       spec.get("min_eye_height_percent"), "%",
                       f"share of the swing, {e.rise_time * 1e12:.0f} ps edges, channel alone", lower=True)
                _check(res.checks, g, f"eye width at {e.bitrate / 1e9:g} Gbit/s", e.width,
                       spec.get("min_eye_width_ui"), "UI", "", lower=True)
            if r.stubs:
                q = r.worst_stub
                f_min = float(spec.get("min_stub_resonance_hz", 3.0 * f_hi))
                _check(res.checks, g, "via stub resonance", q.resonance / 1e9, f_min / 1e9, "GHz",
                       f"{q.length / MM:.2f} mm stub at ({q.x / MM:.1f}, {ys * q.y / MM:.1f}) mm, "
                       f"{len(r.stubs)} stubs on the route", lower=True)
                _place(res.checks, q.x, q.y)
                if res.checks[-1].status == "fail":
                    res.checks[-1].detail += (f"; back-drill it or leave the via on the far layer: at most "
                                              f"{q.length * q.resonance / f_min / MM:.2f} mm of stub")
            res.warnings += [f"{spec['net']}: {w}" for w in r.warnings]
        res.timings["channels"] = time.time() - t0

    # ---- crosstalk
    xp = proj.get("crosstalk")
    if xp:
        from .xtalk import CrosstalkScan
        t0 = time.time()
        say("looking for tracks that run side by side")
        xr = CrosstalkScan(layout, nets=xp.get("nets"), rise_time=xp.get("rise_time_ps", 1000.0) * 1e-12,
                           max_gap=xp.get("max_gap_mm", 0.5) * MM, min_length=xp.get("min_length_mm", 1.0) * MM,
                           refine=(zp or {}).get("refine", 0.5)).run()
        res.crosstalk = xr
        limit = xp.get("max_percent", 5.0)
        seen = []
        for c in xr.couplings:                       # worst first: one check per victim, the ten worst
            if c.victim in seen:
                continue
            seen.append(c.victim)
            if len(seen) > 10:
                break
            end = "near" if c.next >= c.fext else "far"
            _check(res.checks, "crosstalk", f"{c.victim} from {c.aggressor}", 100 * c.worst, limit, "%",
                   f"{end} end, {c.length / MM:.1f} mm side by side at {c.gap / MM:.2f} mm on {c.layer}")
            _place(res.checks, c.x, c.y, c.layer)
            others = len(xr.of(c.victim))
            if others > 1:
                res.checks[-1].detail += (f"; {others} aggressors, at most {100 * max(xr.total(c.victim)):.2f} % "
                                          "if all switch together")
            if res.checks[-1].status == "fail":
                # coupling falls roughly with the square of the centre distance
                k = max(1.1, np.ceil(10 * np.sqrt(100 * c.worst / limit)) / 10)
                res.checks[-1].detail += f"; about {k:.1f}x the centre spacing would meet the limit"
                if c.next < c.fext:                          # the far end grows with the length
                    res.checks[-1].detail += (f", or a run side by side of at most "
                                              f"{c.length * limit / (100 * c.worst) / MM:.1f} mm")
        res.checks.append(Check("crosstalk", "coupled pairs of nets found", float(len(xr.couplings)), None, "", "info",
                                f"rise time {xr.rise_time * 1e12:g} ps, gaps up to {xp.get('max_gap_mm', 0.5):g} mm"))
        res.warnings += [f"crosstalk: {w}" for w in xr.warnings]
        res.timings["crosstalk"] = time.time() - t0

    # ---- delay matching
    if proj.get("timing"):
        from .match import match_groups
        t0 = time.time()
        say("comparing the delays of matched nets")
        groups = [{"name": g.get("name"), "nets": g["nets"],
                   "max_skew": g["max_skew_ps"] * 1e-12 if g.get("max_skew_ps") is not None else None}
                  for g in proj["timing"]]
        res.timing = match_groups(layout, groups, res.zscan, refine=(zp or {}).get("refine", 0.5))
        for g in res.timing:
            if g.nets:
                slow, fast = g.nets[0], g.nets[-1]
                detail = (f"{slow.net} {slow.delay * 1e12:.1f} ps, {fast.net} {fast.delay * 1e12:.1f} ps"
                          if len(g.nets) > 1 else "one net only")
                if g.max_skew is None:
                    res.checks.append(Check("timing", f"{g.name}: delay spread", g.spread * 1e12, None, "ps",
                                            "info", detail))
                else:
                    _check(res.checks, "timing", f"{g.name}: delay spread", g.spread * 1e12, g.max_skew * 1e12,
                           "ps", detail)
                    if res.checks[-1].status == "fail":
                        short = [n for n in g.nets if -n.behind > g.max_skew]
                        res.checks[-1].detail += "; more track would close it: " + ", ".join(
                            f"{n.add_length / MM:.2f} mm on {n.layer} for {n.net}" for n in short[::-1][:6]) \
                            + (" ..." if len(short) > 6 else "")
                        _place(res.checks, fast.x, fast.y, fast.layer)
            res.warnings += [f"timing {g.name}: {w}" for w in g.warnings]
        res.timings["timing"] = time.time() - t0

    # ---- return path at signal vias
    rp = proj.get("return_vias")
    if rp:
        from .returnvia import return_vias
        t0 = time.time()
        say("looking at the return path of signal vias")
        rv = return_vias(layout, rp.get("nets"))
        res.return_vias = rv
        limit = rp.get("max_distance_mm", 3.0)
        worst = {}
        for v in rv.vias:
            if v.kind == "stitch":
                d = np.inf if v.distance is None else v.distance
                if v.net not in worst or d > worst[v.net][0]:
                    worst[v.net] = (d, v)
        for net, (d, v) in sorted(worst.items(), key=lambda q: -q[1][0])[:10]:
            plane = v.net_a or v.net_b
            if np.isfinite(d):
                _check(res.checks, "return vias", f"{net}: nearest {plane} via at a layer change", d / MM, limit, "mm",
                       f"{v.layer_a} to {v.layer_b}, reference goes from {v.plane_a} to {v.plane_b}")
            else:
                res.checks.append(Check("return vias", f"{net}: nearest {plane} via at a layer change", None, limit,
                                        "mm", "fail", f"{v.layer_a} to {v.layer_b}: no via of {plane} joins "
                                        f"{v.plane_a} and {v.plane_b} anywhere"))
            _place(res.checks, v.x, v.y, v.layer_a)
        split = [v for v in rv.vias if v.kind == "split"]
        if split:
            v = split[0]
            res.checks.append(Check("return vias", "layer changes onto a plane of another net", float(len(split)),
                                    None, "", "info", f"first: {v.net} at ({v.x / MM:.1f}, {ys * v.y / MM:.1f}) mm goes "
                                    f"from {v.net_a} ({v.plane_a}) to {v.net_b} ({v.plane_b}); the return current "
                                    "needs a capacitor between the two nearby"))
        res.checks.append(Check("return vias", "layer changes looked at", float(rv.checked), None, "", "info",
                                f"{rv.same_plane} keep their reference plane"))
        res.timings["return_vias"] = time.time() - t0

    # ---- clearance between nets at different voltages
    cp = proj.get("clearance")
    if cp:
        from .clearance import check_clearance
        t0 = time.time()
        say("measuring the spacing between nets at different voltages")
        cr = check_clearance(layout, cp.get("voltages", {}), cp.get("others_v"), cp.get("outer", "coated"),
                             cp["min_mm"] * MM if cp.get("min_mm") is not None else None)
        res.clearance = cr
        rule = (f"{cp['min_mm']:g} mm given" if cp.get("min_mm") is not None else
                "IPC-2221B, " + ("B4 under solder mask" if cp.get("outer", "coated") == "coated" else "B2 bare"))
        for s in cr.spacings[:10]:
            inner = s.layer not in (layout.copper_layers[0], layout.copper_layers[-1])
            _check(res.checks, "clearance", f"{s.net_a} to {s.net_b} ({s.volts:g} V)", s.distance / MM,
                   s.required / MM, "mm", f"on {s.layer}; "
                   + ("IPC-2221B, B1 inner layer" if inner and cp.get("min_mm") is None else rule), lower=True)
            _place(res.checks, s.x, s.y, s.layer)
        short = sum(s.margin < 0 for s in cr.spacings)
        res.checks.append(Check("clearance", "pairs of nets closer than required", float(short), None, "", "info",
                                f"{len(cr.spacings)} pairs come within twice the required spacing"))
        res.warnings += [f"clearance: {w}" for w in cr.warnings]
        res.timings["clearance"] = time.time() - t0

    # ---- plane impedance
    if proj.get("pdn"):
        from .planepair import plane_pair, port_at, suggest_decaps
        t0 = time.time()
        for spec in proj["pdn"]:
            say(f"plane impedance of {spec['net']}")
            cav = plane_pair(layout, spec["net"], spec.get("ground"),
                             default_esr=spec.get("default_esr_mohm", 15.0) * 1e-3,
                             default_esl=(spec["default_esl_nh"] * 1e-9 if spec.get("default_esl_nh") is not None
                                          else None),
                             decap_values=spec.get("decaps"))
            ports = spec.get("port") or spec.get("ports")
            for port in ([ports] if isinstance(ports, str) else ports):
                port_at(cav, layout, port)
            f_lo, f_hi = spec.get("f_min_hz", 1e5), spec.get("f_max_hz", 1e9)
            r = cav.solve(np.logspace(np.log10(f_lo), np.log10(max(f_hi, 2e9)), spec.get("points", 180)))
            res.pdn[spec["net"]] = (r, spec)
            target = spec.get("target_mohm")
            if target is None and spec.get("transient_a"):
                rail_v = next((s["voltage"] for rl in proj.get("rails") or [] if rl["net"] == spec["net"]
                               for s in rl.get("sources") or []), None)
                if rail_v:
                    target = 1e3 * rail_v * spec.get("ripple_percent", 5.0) / 100 / spec["transient_a"]
                    spec["target_mohm"] = target
            for port in r.z:
                zmax, f = r.peak(port, f_max=f_hi, f_min=f_lo)
                _check(res.checks, f"plane impedance {spec['net']}", f"|Z| at {port} up to {f_hi / 1e6:g} MHz",
                       zmax * 1e3, target, "mohm", f"worst at {f / 1e6:.3g} MHz")
                where = _pads_centre(layout, port, spec["net"])
                if where:
                    _place(res.checks, *where)
                if target and res.checks[-1].status == "fail":
                    loops = sorted(c.esl for c in r.decaps if c.mount and "assumed" not in c.mount)
                    sg = suggest_decaps(r, port, target * 1e-3, f_lo, f_hi,   # mounted like the best ones there
                                        esl=(spec["default_esl_nh"] * 1e-9 if spec.get("default_esl_nh") is not None
                                             else loops[len(loops) // 4] if loops else 0.8e-9))
                    if sg.added:
                        res.checks[-1].detail += "; " + sg.text()
                        r.suggested[port] = sg
            res.warnings += [f"{spec['net']}: {w}" for w in r.warnings]
        res.timings["plane impedance"] = time.time() - t0
    return res


# --------------------------------------------------------------------- init
def power_net_candidates(layout, limit=8):
    """Nets that look like supply rails: named like one, or drawn with
    copper pours and many pads."""
    stats = layout.net_stats()
    out = []
    for net, s in stats.items():
        if _GROUND_NAME.match(net):
            continue
        score = 3 * bool(_POWER_NAME.match(net)) + min(s["polygons"], 3) + min(s["pads"] / 10.0, 2)
        if score >= 2 and s["pads"] >= 2:
            out.append((score, net))
    return [n for _, n in sorted(out, key=lambda q: (-q[0], q[1]))[:limit]]


def _guess_ends(layout, net):
    """Likely source and sinks of a rail from the reference designators."""
    by_ref = {}
    for p in layout.net_pads(net):
        if p.ref:
            by_ref.setdefault(p.ref, []).append(p)

    def cls(ref):
        return re.match(r"[A-Za-z]*", ref).group(0).upper()
    order = ["J", "P", "CN", "X", "L", "FB", "F", "TP"]
    srcs = sorted((r for r in by_ref if cls(r) in order), key=lambda r: (order.index(cls(r)), r))
    loads = sorted(r for r in by_ref if cls(r) in ("U", "IC", "Q", "M", "D", "LED", "K"))
    if not srcs and loads:
        srcs, loads = loads[:1], loads[1:]
    return srcs[:1], [r for r in loads if r not in srcs[:1]][:8]


def guess_rail(layout, net):
    """A rail entry for ``net`` with guessed ends and placeholder values."""
    if net not in layout.nets:
        raise KeyError(f"net {net!r} is not in the layout")
    srcs, loads = _guess_ends(layout, net)
    if not srcs or not loads:                    # fall back to the parts with the most pads on the net
        count = {}
        for p in layout.net_pads(net):
            if p.ref:
                count[p.ref] = count.get(p.ref, 0) + 1
        refs = sorted(count, key=lambda r: (-count[r], r))
        if len(refs) < 2:
            raise ValueError(f"net {net!r} touches fewer than two parts")
        srcs, loads = srcs or refs[:1], [r for r in refs if r not in (srcs or refs[:1])][:8]
    m = re.search(r"(\d+)V(\d*)", net.upper())
    volt = float(f"{m.group(1)}.{m.group(2) or 0}") if m else 5.0
    return {"net": net, "sources": [{"pads": s, "voltage": volt} for s in srcs],
            "sinks": [{"pads": l, "current": 0.5} for l in loads]}


def starter_project(board_path, layout=None):
    """A project dict with guessed rails for ``fempcb init``; the voltages
    and currents are placeholders to be edited."""
    layout = layout or read_layout(board_path)
    rails, left_out = [], []
    for net in power_net_candidates(layout):
        srcs, loads = _guess_ends(layout, net)
        if not srcs or not loads:
            left_out.append(net)
            continue
        m = re.search(r"(\d+)V(\d*)", net.upper())
        volt = float(f"{m.group(1)}.{m.group(2) or 0}") if m else 5.0
        rails.append({"net": net,
                      "sources": [{"pads": s, "voltage": volt} for s in srcs],
                      "sinks": [{"pads": l, "current": 0.5} for l in loads]})
    powered = sorted({s["pads"] for r in rails for s in r["sinks"]})[:6]
    pairs = sorted(n for n in layout.nets if re.search(r"(_P|_N|\+|-|DP|DM)$", n) and
                   any(t.net == n for t in layout.tracks))
    proj = {
        "name": layout.name or os.path.splitext(os.path.basename(board_path))[0],
        "board": os.path.basename(board_path),
        "limits": {k: v for k, v in DEFAULT_LIMITS.items() if v is not None},
        "rails": rails,
        "thermal": {"ambient_c": 25.0, "h_top": 10.0, "h_bot": 10.0, "emissivity": 0.9,
                    "components": [{"ref": r, "power_w": 0.25} for r in powered]},
    }
    if any("no stackup" in w for w in layout.warnings):
        # the file gave none: put the guess in the project, where it can be corrected
        proj["stackup"] = _stackup_entries(layout)
    if pairs:
        proj["impedance"] = {"targets": [{"nets": pairs[:8], "zdiff": 100.0, "tolerance_percent": 10.0}]}
        proj["crosstalk"] = {"nets": pairs[:8], "rise_time_ps": 200.0, "max_percent": 5.0}
        from .zscan import pair_partner
        done, groups = set(), []
        for n in pairs[:8]:
            q = pair_partner(n, layout.nets)
            if q and q not in done and n not in done and any(t.net == q for t in layout.tracks):
                done |= {n, q}
                groups.append({"name": os.path.commonprefix([n, q]).rstrip("_-.") or n, "nets": sorted([n, q]),
                               "max_skew_ps": 5.0})
        if groups:
            proj["timing"] = groups
    if left_out:
        proj["note"] = ("likely rails with no source and load that could be guessed, add them by hand: "
                        + ", ".join(left_out[:12]))
    return proj
