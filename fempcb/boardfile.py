"""Run IR-drop and thermal analyses from a JSON board description.

Schema (lengths in millimetres, rectangles are ``[x0, y0, x1, y1]``)::

    {
      "mesh_mm": 0.5,
      "outline": {"add": [[...]], "cut": [[...]], "holes": [[cx, cy, r]]},
      "copper":  {"thickness_um": 70,
                  "sources": [{"name": "VRM", "rect": [...], "voltage": 1.0}],
                  "sinks":   [{"name": "CPU", "rect": [...], "current": 25}]},
      "thermal": {"layers": [[0.07, 1.0], [1.5, 0.0]],      # [thickness_mm, copper fraction]
                  "h_top": 10, "h_bot": 10, "t_amb": 40,
                  "heat":  [{"name": "U1", "rect": [...], "power": 0.8}],
                  "fixed": [{"name": "mount", "rect": [...], "temperature": 45}]}
    }

``copper`` alone gives the IR drop, ``thermal`` alone the temperature, and
both together the coupled electro-thermal solution.  Instead of ``layers``
the thermal block may give ``k`` (W/m/K) and ``thickness_mm`` directly.
"""
from __future__ import annotations

import json

from .board import Board
from .dc import PlaneDC
from .thermal import ThermalBoard, effective_k, solve_electrothermal

MM = 1e-3


def _rect(r):
    if len(r) != 4:
        raise ValueError(f"rectangle needs 4 numbers, got {r}")
    return tuple(v * MM for v in r)


def run_board(spec):
    """Run the analyses described by ``spec`` (a dict or a JSON file path).

    Returns a dict with any of the keys ``dc`` (:class:`DCResult`),
    ``thermal`` (:class:`ThermalResult`) and ``iterations``.
    """
    if not isinstance(spec, dict):
        with open(spec) as fh:
            spec = json.load(fh)
    outline = spec.get("outline") or {}
    if not outline.get("add"):
        raise ValueError('"outline.add" must list at least one rectangle')
    board = Board()
    for r in outline["add"]:
        board.add_rect(*_rect(r))
    for r in outline.get("cut", []):
        board.cut_rect(*_rect(r))
    for cx, cy, rad in outline.get("holes", []):
        board.cut_circle(cx * MM, cy * MM, rad * MM)
    h = spec.get("mesh_mm", 0.5) * MM

    dc = th = None
    if "copper" in spec:
        cu = spec["copper"]
        dc = PlaneDC(board, cu.get("thickness_um", 35.0) * 1e-6, cu.get("sigma", 5.8e7))
        for s in cu.get("sources", []):
            dc.add_source(s["name"], _rect(s["rect"]), s["voltage"])
        for s in cu.get("sinks", []):
            dc.add_sink(s["name"], _rect(s["rect"]), s["current"])
    if "thermal" in spec:
        t = spec["thermal"]
        if "layers" in t:
            k, thick = effective_k([(a * MM, f) for a, f in t["layers"]])
        elif "k" in t and "thickness_mm" in t:
            k, thick = t["k"], t["thickness_mm"] * MM
        else:
            raise ValueError('"thermal" needs "layers" or both "k" and "thickness_mm"')
        th = ThermalBoard(board, k, thick, t.get("h_top", 10.0), t.get("h_bot", 10.0),
                          t.get("t_amb", 25.0))
        for s in t.get("heat", []):
            th.add_heat(s["name"], _rect(s["rect"]), s["power"])
        for s in t.get("fixed", []):
            th.add_fixed(s["name"], _rect(s["rect"]), s["temperature"])

    if dc and th:
        rd, rt, it = solve_electrothermal(dc, th, h)
        return {"dc": rd, "thermal": rt, "iterations": it}
    if dc:
        return {"dc": dc.solve(h)}
    if th:
        return {"thermal": th.solve(h)}
    raise ValueError('nothing to solve: add a "copper" and/or "thermal" block')


def plot_board(results, path):
    """Save the voltage-drop and temperature maps of :func:`run_board`."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plot import plot_nodal

    keys = [k for k in ("dc", "thermal") if k in results]
    fig, axes = plt.subplots(1, len(keys), figsize=(6.5 * len(keys), 5), squeeze=False)
    for ax, key in zip(axes[0], keys):
        r = results[key]
        if key == "dc":
            plot_nodal(r.mesh, (r.voltage.max() - r.voltage) * 1e3, ax=ax, label="drop (mV)", levels=12)
            ax.set_title(f"IR drop, copper loss {r.power:.2f} W")
        else:
            plot_nodal(r.mesh, r.temperature, ax=ax, cmap="inferno", label="T (C)", levels=12)
            ax.set_title(f"Temperature, peak {r.t_max:.1f} C")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
