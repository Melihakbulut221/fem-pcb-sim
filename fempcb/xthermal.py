"""Trace self-heating on the same cross-section used for the impedance.

The solid parts of a :class:`fempcb.CrossSection` (dielectrics and copper)
conduct heat; every surface that faces air convects.  The problem is linear,
so it is solved once per conductor for 1 W/m and stored as a thermal
resistance matrix.  Currents, the temperature coefficient of copper and
mutual heating between neighbouring traces are then closed-form algebra.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from . import fem
from .mesh import submesh
from .thermal import ALPHA_CU, K_COPPER


@dataclass
class ThermalLine:
    """Thermal model of the conductors of a cross-section.

    ``theta[i, j]`` is the mean temperature rise of conductor i in kelvin per
    W/m dissipated in conductor j.  ``r20`` is the DC resistance at 20 C in
    ohm/m.
    """

    names: list
    theta: np.ndarray
    r20: np.ndarray
    t_amb: float
    alpha: float = ALPHA_CU
    mesh: object = field(repr=False, default=None)
    rise: np.ndarray = field(repr=False, default=None)   # nodal rise per W/m, (n_nodes, n)
    xsection: object = field(repr=False, default=None)

    @property
    def n(self):
        return len(self.names)

    def solve(self, currents):
        """Steady temperatures for the given DC (or RMS) currents in amperes.

        Returns a dict with ``temperature`` (C), ``rise`` (K), ``power``
        (W/m) and ``resistance`` (ohm/m, hot) per conductor.
        """
        cur = np.broadcast_to(np.atleast_1d(np.asarray(currents, dtype=float)), (self.n,))
        a = cur**2 * self.r20
        loop = self.theta * a[None, :] * self.alpha
        if np.max(np.abs(np.linalg.eigvals(loop))) >= 1.0:
            raise RuntimeError("thermal runaway: copper heats faster than the board can shed")
        temp = np.linalg.solve(np.eye(self.n) - loop,
                               self.t_amb + self.theta @ (a * (1.0 - 20.0 * self.alpha)))
        factor = 1.0 + self.alpha * (temp - 20.0)
        return {"temperature": temp, "rise": temp - self.t_amb,
                "power": a * factor, "resistance": self.r20 * factor}

    def field(self, currents):
        """Nodal temperature map (C) on ``self.mesh`` for the given currents."""
        return self.t_amb + self.rise @ self.solve(currents)["power"]

    def ampacity(self, rise, index=0):
        """Current in conductor ``index`` alone that heats it by ``rise`` K."""
        temp = self.t_amb + rise
        power = rise / self.theta[index, index]
        return float(np.sqrt(power / (self.r20[index] * (1.0 + self.alpha * (temp - 20.0)))))

    def summary(self, currents):
        res = self.solve(currents)
        cur = np.broadcast_to(np.atleast_1d(np.asarray(currents, dtype=float)), (self.n,))
        lines = []
        for k, nm in enumerate(self.names):
            lines.append(f"{nm}: {cur[k]:g} A -> {res['temperature'][k]:.1f} C "
                         f"(rise {res['rise'][k]:.1f} K), {res['power'][k]:.3f} W/m, "
                         f"{res['resistance'][k] * 1e3:.1f} mohm/m hot")
        lines.append(f"thermal resistance = {self.theta[0, 0]:.2f} K per W/m")
        return "\n".join(lines)


def solve_line_thermal(xs, h_top=10.0, h_bot=10.0, t_amb=25.0, plane_t=35e-6,
                       k_copper=K_COPPER, alpha=ALPHA_CU, mesh=None):
    """Build the :class:`ThermalLine` of a cross-section.

    Parameters
    ----------
    h_top, h_bot : float
        Convection coefficients in W/(m^2 K).  ``h_bot`` applies to the
        bottom of the window, ``h_top`` to every other surface facing air.
        The left and right window edges are adiabatic, so the window width is
        the board width that is available to spread the heat.
    plane_t : float
        Copper thickness given to the PEC bottom/top walls (the reference
        planes) for lateral heat spreading; 0 disables it.
    """
    sig = xs.signals
    if not sig:
        raise ValueError("no signal conductor defined")
    if any(c.y1 <= c.y0 for c in sig):
        raise ValueError("thermal analysis needs traces with a thickness (t > 0)")
    if mesh is None:
        mesh = xs.build_mesh(h_edge=xs._min_feature() / 12.0, growth=1.25)
    tol = 1e-9 * max(xs.width, xs.height)
    cx, cy = mesh.centroid[:, 0], mesh.centroid[:, 1]

    def inside(r):
        return (cx > r.x0) & (cx < r.x1) & (cy > r.y0) & (cy < r.y1)

    k = np.zeros(mesh.n_tris)
    for d in xs.dielectrics:
        k[inside(d)] = d.k_th
    owner = -np.ones(mesh.n_tris, dtype=np.int64)
    for c in xs.conductors:
        if c.y1 > c.y0:
            k[inside(c)] = k_copper
    for j, c in enumerate(sig):
        owner[inside(c)] = j
    active = k > 0
    sub, _ = submesh(mesh, active)
    k, owner = k[active], owner[active]

    A = fem.stiffness(sub, k).tolil()
    # edges that belong to one triangle only = surface of the solid
    t = sub.tris
    e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    surf = uniq[counts == 1]
    p0, p1 = sub.nodes[surf[:, 0]], sub.nodes[surf[:, 1]]
    length = np.hypot(*(p1 - p0).T)
    mid = 0.5 * (p0 + p1)
    vertical = np.abs(p1[:, 0] - p0[:, 0]) < tol
    side = vertical & ((mid[:, 0] < tol) | (mid[:, 0] > xs.width - tol))
    bottom = ~vertical & (mid[:, 1] < tol)
    top = ~vertical & (mid[:, 1] > xs.height - tol)

    rows, cols, vals = [], [], []

    def add_edges(mask, diag, off):
        a, b = surf[mask, 0], surf[mask, 1]
        rows.extend([a, b, a, b])
        cols.extend([a, b, b, a])
        vals.extend([diag[mask], diag[mask], off[mask], off[mask]])

    h = np.where(bottom, h_bot, h_top) * ~side
    add_edges(h > 0, h * length / 3.0, h * length / 6.0)        # convection (Robin)
    if plane_t > 0:                                             # heat spreading in the planes
        plane = (bottom & (xs.walls["bottom"] == "pec")) | (top & (xs.walls["top"] == "pec"))
        g = k_copper * plane_t / length
        add_edges(plane, g, -g)
    n = sub.n_nodes
    S = (A.tocsr() + sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                   shape=(n, n)).tocsr())

    areas = np.array([sub.area[owner == j].sum() for j in range(len(sig))])
    F = np.column_stack([fem.load(sub, (owner == j) / areas[j]) for j in range(len(sig))])
    rise = fem.solve(S, F)
    tri_rise = sub.tri_mean(rise)
    theta = np.array([[np.sum(tri_rise[owner == i, j] * sub.area[owner == i]) / areas[i]
                       for j in range(len(sig))] for i in range(len(sig))])
    r20 = np.array([1.0 / (xs.sigma * (c.x1 - c.x0) * (c.y1 - c.y0)) for c in sig])
    return ThermalLine(names=[c.name for c in sig], theta=theta, r20=r20, t_amb=float(t_amb),
                       alpha=alpha, mesh=sub, rise=rise, xsection=xs)
