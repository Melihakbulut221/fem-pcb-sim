"""DC IR-drop in a copper shape (power plane, pour, wide trace)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import fem
from .board import nodes_in, tris_in


@dataclass
class DCResult:
    mesh: object = field(repr=False)
    voltage: np.ndarray = field(repr=False)        # V at nodes
    current_density: np.ndarray = field(repr=False)  # A/m (sheet), per triangle
    power_density: np.ndarray = field(repr=False)  # W/m^2, per triangle
    source_current: dict                           # A delivered by each source
    sink_voltage: dict                             # mean V at each sink
    power: float                                   # total copper loss, W

    @property
    def j_mag(self):
        return np.hypot(self.current_density[:, 0], self.current_density[:, 1])

    def summary(self):
        out = [f"copper loss    = {self.power * 1e3:.3f} mW",
               f"voltage range  = {self.voltage.min():.5f} .. {self.voltage.max():.5f} V"]
        for k, v in self.source_current.items():
            out.append(f"source {k}: {v:.4f} A")
        for k, v in self.sink_voltage.items():
            out.append(f"sink   {k}: {v:.5f} V")
        return "\n".join(out)


class PlaneDC:
    """Steady current flow in a thin conducting sheet.

    Solves div(sigma * t * grad V) = j_sink on a :class:`fempcb.Board` shape.
    Sources are equipotential pads (VRM output, connector); sinks draw a
    current spread evenly over their pad area.
    """

    def __init__(self, board, thickness=35e-6, sigma=5.8e7):
        self.board = board
        self.thickness = float(thickness)
        self.sigma = float(sigma)
        self.sources = {}
        self.sinks = {}

    def add_source(self, name, rect, voltage):
        self.sources[name] = (self.board.mark(rect), float(voltage))
        return self

    def add_sink(self, name, rect, current):
        self.sinks[name] = (self.board.mark(rect), float(current))
        return self

    @property
    def sheet_resistance(self):
        return 1.0 / (self.sigma * self.thickness)

    def solve(self, h, sigma_scale=None):
        """Solve on a mesh of element size ``h``.

        ``sigma_scale`` is an optional per-triangle multiplier on the
        conductivity (used for temperature-dependent copper).
        """
        if not self.sources:
            raise ValueError("at least one voltage source is needed")
        mesh = self.board.mesh(h)
        bx0, by0, bx1, by1 = self.board.bbox
        tol = 1e-9 * max(bx1 - bx0, by1 - by0)
        g = np.full(mesh.n_tris, self.sigma * self.thickness)
        if sigma_scale is not None:
            g = g * sigma_scale
        K = fem.stiffness(mesh, g)

        rhs = np.zeros(mesh.n_nodes)
        sink_tris = {}
        for name, (rect, cur) in self.sinks.items():
            tr = tris_in(mesh, rect)
            if len(tr) == 0:
                raise ValueError(f"sink {name!r} does not overlap the copper")
            dens = np.zeros(mesh.n_tris)
            dens[tr] = -cur / mesh.area[tr].sum()
            rhs += fem.load(mesh, dens)
            sink_tris[name] = tr

        fixed, values, src_nodes = [], [], {}
        for name, (rect, volt) in self.sources.items():
            nd = nodes_in(mesh, rect, tol)
            if len(nd) == 0:
                raise ValueError(f"source {name!r} does not overlap the copper")
            src_nodes[name] = nd
            fixed.append(nd)
            values.append(np.full(len(nd), volt))
        fixed = np.concatenate(fixed)
        values = np.concatenate(values)
        if len(np.unique(fixed)) != len(fixed):
            raise ValueError("voltage sources overlap")

        v = fem.solve(K, rhs, fixed, values)
        grad = mesh.gradient(v)
        jd = -g[:, None] * grad
        pd = np.sum(grad * grad, axis=1) * g
        reaction = K @ v - rhs
        return DCResult(
            mesh=mesh, voltage=v, current_density=jd, power_density=pd,
            source_current={k: float(reaction[nd].sum()) for k, nd in src_nodes.items()},
            sink_voltage={k: float(np.average(mesh.tri_mean(v)[tr], weights=mesh.area[tr]))
                          for k, tr in sink_tris.items()},
            power=float(np.sum(pd * mesh.area)))
