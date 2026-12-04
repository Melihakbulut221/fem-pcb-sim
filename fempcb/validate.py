"""Check a project before it runs: unknown keys and values that make no sense.

A misspelt key is otherwise read as "not given", and the run passes on fewer
checks than its author meant.  Everything found is reported in one error.
"""
from __future__ import annotations

import difflib
import math

from .project import DEFAULT_LIMITS

_LIMITS = set(DEFAULT_LIMITS) | {"drop_mv", "drop_percent", "current_density_a_mm2", "via_current_a",
                                 "board_temp_c", "junction_temp_c", "impedance_tolerance_percent",
                                 "max_plane_gap_mm", "max_unreferenced_mm"}
_TERMINAL = {"pads", "polygons", "name", "voltage", "current", "r_series"}
_KEYS = {
    "": {"name", "board", "stackup", "limits", "rails", "thermal", "impedance", "channels", "crosstalk",
         "timing", "clearance", "return_vias", "pdn", "pitch_mm", "copper_temp_c"},
    "limits": _LIMITS,
    "rails[]": {"net", "sources", "sinks", "return", "limits", "copper_temp_c", "plating_um", "name"},
    "rails[].sources[]": _TERMINAL, "rails[].sinks[]": _TERMINAL,
    "rails[].limits": _LIMITS,
    "thermal": {"ambient_c", "h_top", "h_bot", "emissivity", "airflow_m_s", "components", "couple_joule",
                "edge_sinks", "mounts", "k_dielectric", "pitch_mm", "suggest", "transient_s", "transient_steps"},
    "thermal.components[]": {"ref", "power_w", "theta_jb", "theta_jc", "theta_sa", "limit_c"},
    "thermal.edge_sinks[]": {"side", "temperature_c", "r_per_length"},
    "thermal.mounts[]": {"x_mm", "y_mm", "temperature_c", "resistance", "radius_mm"},
    "impedance": {"targets", "limits", "min_length_mm", "refine", "scan_all"},
    "impedance.limits": _LIMITS,
    "impedance.targets[]": {"nets", "z0", "zdiff", "tolerance_percent", "yield_min_percent", "tolerances"},
    "impedance.targets[].tolerances": {"width_um", "height_percent", "eps_percent", "copper_percent"},
    "channels[]": {"net", "partner", "from", "to", "from_n", "to_n", "z_ref", "f_max_hz", "f_min_hz", "points",
                   "max_insertion_loss_db", "min_return_loss_db", "max_delay_ps", "max_skew_ps",
                   "min_stub_resonance_hz", "bitrate_gbps", "rise_time_ps", "min_eye_height_percent",
                   "min_eye_width_ui", "name"},
    "crosstalk": {"nets", "rise_time_ps", "max_percent", "max_gap_mm", "min_length_mm"},
    "timing[]": {"name", "nets", "max_skew_ps"},
    "clearance": {"voltages", "others_v", "outer", "min_mm"},
    "return_vias": {"nets", "max_distance_mm"},
    "pdn[]": {"net", "port", "ports", "ground", "f_max_hz", "f_min_hz", "points", "target_mohm", "transient_a",
              "ripple_percent", "decaps", "default_esl_nh", "default_esr_mohm", "name"},
}
_LISTS = {"rails", "channels", "timing", "pdn", "sources", "sinks", "components", "edge_sinks", "mounts", "targets"}
_DICTS = {"limits", "thermal", "impedance", "crosstalk", "clearance", "return_vias", "tolerances"}
# (low, low is allowed, high) of numbers by key name, wherever the key stands
_RANGE = {
    "current": (0, True, 1e6), "power_w": (0, True, 1e6), "voltage": (0, False, 1e6),
    "r_series": (0, True, 1e9), "ambient_c": (-273.15, False, 1e4), "temperature_c": (-273.15, False, 1e4),
    "h_top": (0, True, 1e6), "h_bot": (0, True, 1e6), "emissivity": (0, True, 1), "airflow_m_s": (0, True, 300),
    "transient_s": (0, False, 1e9), "transient_steps": (1, True, 1e5), "pitch_mm": (0, False, 100),
    "theta_jb": (0, False, 1e6), "theta_jc": (0, True, 1e6), "theta_sa": (0, True, 1e6),
    "resistance": (0, False, 1e9), "r_per_length": (0, False, 1e9), "radius_mm": (0, False, 1e3),
    "k_dielectric": (0, False, 1e3), "z0": (0, False, 1e4), "zdiff": (0, False, 1e4), "z_ref": (0, False, 1e4),
    "tolerance_percent": (0, False, 100), "yield_min_percent": (0, True, 100),
    "f_max_hz": (0, False, 1e12), "f_min_hz": (0, False, 1e12), "points": (2, True, 1e5),
    "bitrate_gbps": (0, False, 1e3), "rise_time_ps": (0, False, 1e9), "max_percent": (0, False, 100),
    "max_gap_mm": (0, False, 1e3), "min_length_mm": (0, True, 1e4), "max_skew_ps": (0, False, 1e9),
    "max_delay_ps": (0, False, 1e9), "max_distance_mm": (0, False, 1e3), "min_mm": (0, False, 1e3),
    "target_mohm": (0, False, 1e9), "transient_a": (0, False, 1e6), "ripple_percent": (0, False, 100),
    "default_esl_nh": (0, True, 1e6), "default_esr_mohm": (0, True, 1e9), "plating_um": (0, False, 1e3),
    "refine": (0, False, 10), "min_eye_height_percent": (0, True, 100), "min_eye_width_ui": (0, True, 1),
    "max_insertion_loss_db": (0, False, 1e3), "min_return_loss_db": (0, False, 1e3),
    "min_stub_resonance_hz": (0, False, 1e13), "limit_c": (-273.15, False, 1e4),
    "copper_temp_c": (-273.15, False, 1e4),
}


def _number(key, v, where, out):
    lo, lo_ok, hi = _RANGE[key]
    if v is None:
        return
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        out.append(f"{where}: {v!r} is not a number")
    elif v < lo or (v == lo and not lo_ok) or v > hi:
        out.append(f"{where}: {v:g} is out of range (must be {'at least' if lo_ok else 'above'} {lo:g})")


def _walk(node, path, label, out):
    known = _KEYS.get(path)
    for k, v in node.items():
        if k.startswith("_") or k in ("comment", "note"):
            continue
        where = f"{label}.{k}" if label else k
        if known is not None and k not in known:
            near = difflib.get_close_matches(k, sorted(known), 1, 0.6)
            out.append(f"unknown key {where!r}" + (f" (did you mean {near[0]!r}?)" if near else ""))
            continue
        sub = f"{path}.{k}".lstrip(".")
        if path in ("limits", "rails[].limits", "impedance.limits"):
            floor_ok = k.startswith("max_")                  # a length that may be zero
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                                  or v < 0 or (v == 0 and not floor_ok)):
                out.append(f"{where}: a limit must be a number above zero, not {v!r}")
        elif k in _RANGE and not isinstance(v, (dict, list)):
            _number(k, v, where, out)
        elif k in _LISTS and sub + "[]" in _KEYS:
            if not isinstance(v, list):
                out.append(f"{where} must be a list")
                continue
            for i, item in enumerate(v):
                if isinstance(item, dict):
                    _walk(item, sub + "[]", f"{where}[{i}]", out)
                else:
                    out.append(f"{where}[{i}] must be an object")
        elif k in _DICTS and sub in _KEYS:
            if not isinstance(v, dict):
                out.append(f"{where} must be an object")
            else:
                _walk(v, sub, where, out)


def validate_project(proj):
    """Raise ValueError naming every unknown key and impossible value."""
    if not isinstance(proj, dict):
        raise ValueError("a project is a JSON object ({ ... }) with at least \"board\"")
    out = []
    if not isinstance(proj.get("board"), str) or not proj.get("board"):
        out.append("\"board\" (the layout file) is missing")
    _walk(proj, "", "", out)
    for i, rail in enumerate(proj.get("rails") or [] if isinstance(proj.get("rails"), list) else []):
        if isinstance(rail, dict):
            if not rail.get("net"):
                out.append(f"rails[{i}]: \"net\" is missing")
            for side, need in (("sources", "voltage"), ("sinks", "current")):
                for j, s in enumerate(rail.get(side) or [] if isinstance(rail.get(side), list) else []):
                    if isinstance(s, dict) and need not in s:
                        out.append(f"rails[{i}].{side}[{j}]: \"{need}\" is missing")
                    if isinstance(s, dict) and not (s.get("pads") or s.get("polygons")):
                        out.append(f"rails[{i}].{side}[{j}]: \"pads\" is missing")
    th = proj.get("thermal")
    if isinstance(th, dict):
        for j, c in enumerate(th.get("components") or [] if isinstance(th.get("components"), list) else []):
            if isinstance(c, dict):
                for need in ("ref", "power_w"):
                    if need not in c:
                        out.append(f"thermal.components[{j}]: \"{need}\" is missing")
        if th.get("airflow_m_s") is None and not th.get("edge_sinks") and not th.get("mounts") and \
                all(th.get(k, 1) == 0 for k in ("h_top", "h_bot", "emissivity")):
            out.append("thermal: h_top, h_bot and emissivity are all zero, the board has no way to lose heat")
    if out:
        raise ValueError("the project has " + (f"{len(out)} problems:\n  " if len(out) > 1 else "a problem: ")
                         + "\n  ".join(out))
