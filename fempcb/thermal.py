"""Steady-state board temperature (2-D, thickness-averaged)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import fem
from .board import nodes_in, tris_in

K_COPPER = 390.0
K_FR4 = 0.3
ALPHA_CU = 0.00393  # 1/K, resistivity temperature coefficient of copper


def effective_k(layers, k_dielectric=K_FR4, k_copper=K_COPPER):
    """In-plane conductivity and total thickness of a stackup.

    ``layers`` is a list of ``(thickness, copper_fraction)``; a pure
    dielectric layer has fraction 0, a solid plane 1.  Layers conduct in
    parallel in the plane, so the thickness-weighted mean applies.
    Returns ``(k_eff, total_thickness)``.
    """
    t = np.array([l[0] for l in layers], dtype=float)
    f = np.array([l[1] for l in layers], dtype=float)
    k = f * k_copper + (1.0 - f) * k_dielectric
    return float(np.sum(k * t) / t.sum()), float(t.sum())


@dataclass
class ThermalResult:
    mesh: object = field(repr=False)
    temperature: np.ndarray = field(repr=False)  # deg C at nodes
    power_in: float                              # W injected
    power_convected: float                       # W leaving by convection
    power_fixed: float                           # W leaving through fixed-T pads

    @property
    def t_max(self):
        return float(self.temperature.max())

    def summary(self):
        return (f"T max = {self.t_max:.2f} C, T min = {self.temperature.min():.2f} C\n"
                f"power in {self.power_in:.3f} W = convected {self.power_convected:.3f} W"
                f" + to fixed pads {self.power_fixed:.3f} W")


class ThermalBoard:
    """Thin-board heat spreading with convection from both faces.

    Solves  -div(k t grad T) + (h_top + h_bot) (T - T_amb) = q  where q is the
    dissipated power per board area.
    """

    def __init__(self, board, k_inplane, thickness, h_top=10.0, h_bot=10.0, t_amb=25.0):
        self.board = board
        self.k = float(k_inplane)
        self.thickness = float(thickness)
        self.h = float(h_top) + float(h_bot)
        self.t_amb = float(t_amb)
        self.heats = {}
        self.fixed = {}

    def add_heat(self, name, rect, power):
        """A component dissipating ``power`` watts over its footprint."""
        self.heats[name] = (self.board.mark(rect), float(power))
        return self

    def add_fixed(self, name, rect, temperature):
        """A region held at a temperature (chassis mount, cold plate)."""
        self.fixed[name] = (self.board.mark(rect), float(temperature))
        return self

    def solve(self, h, extra_q=None):
        """Solve on element size ``h``; ``extra_q`` is an additional
        per-triangle heat density in W/m^2 (for example Joule heating)."""
        mesh = self.board.mesh(h)
        bx0, by0, bx1, by1 = self.board.bbox
        tol = 1e-9 * max(bx1 - bx0, by1 - by0)
        A = fem.stiffness(mesh, self.k * self.thickness)
        M = fem.mass(mesh, self.h)
        q = np.zeros(mesh.n_tris)
        for name, (rect, p) in self.heats.items():
            tr = tris_in(mesh, rect)
            if len(tr) == 0:
                raise ValueError(f"heat source {name!r} does not overlap the board")
            q[tr] += p / mesh.area[tr].sum()
        if extra_q is not None:
            q = q + extra_q
        rhs = fem.load(mesh, q + self.h * self.t_amb)
        fixed, values = [], []
        for name, (rect, temp) in self.fixed.items():
            nd = nodes_in(mesh, rect, tol)
            fixed.append(nd)
            values.append(np.full(len(nd), temp))
        if fixed:
            fixed, values = np.concatenate(fixed), np.concatenate(values)
        elif self.h <= 0:
            raise ValueError("no heat path: need convection or a fixed-temperature pad")
        else:
            fixed, values = None, None
        S = (A + M).tocsr()
        temp = fem.solve(S, rhs, fixed, values)
        p_in = float(np.sum(q * mesh.area))
        p_conv = float(np.sum(M @ temp) - self.h * self.t_amb * mesh.area.sum())
        return ThermalResult(mesh=mesh, temperature=temp, power_in=p_in,
                             power_convected=p_conv, power_fixed=p_in - p_conv)


def solve_electrothermal(dc, thermal, h, alpha=ALPHA_CU, t_ref=20.0, tol=0.01, max_iter=30):
    """Couple a :class:`PlaneDC` and a :class:`ThermalBoard` on the same board.

    Copper resistivity rises with temperature, rho = rho_ref (1 + alpha (T -
    t_ref)), which raises the Joule heating, which raises the temperature.
    Fixed-point iteration until the peak temperature changes by < ``tol`` K.
    Returns ``(dc_result, thermal_result, iterations)``.
    """
    if dc.board is not thermal.board:
        raise ValueError("both solvers must share the same Board")
    mesh = dc.board.mesh(h)
    scale = np.ones(mesh.n_tris)
    last = None
    for it in range(1, max_iter + 1):
        rd = dc.solve(h, sigma_scale=scale)
        rt = thermal.solve(h, extra_q=rd.power_density)
        t_tri = mesh.tri_mean(rt.temperature)
        scale = 1.0 / (1.0 + alpha * (t_tri - t_ref))
        if last is not None and abs(rt.t_max - last) < tol:
            return rd, rt, it
        last = rt.t_max
    raise RuntimeError("electro-thermal iteration did not converge (thermal runaway?)")
