"""2-D quasi-TEM field solver for PCB transmission-line cross-sections.

Solves Laplace's equation on the cross-section once with the real dielectrics
and once with every dielectric replaced by air.  From the two capacitance
matrices follow the per-unit-length L, C, the characteristic and modal
impedances, the dielectric loss (complex permittivity) and the skin-effect
conductor loss (surface-current perturbation).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import fem
from .analytic import C0, EPS0, ETA0
from .mesh import graded_axis, merge_breaks, tensor_mesh
from .tline import TLine


@dataclass
class _Rect:
    x0: float
    x1: float
    y0: float
    y1: float


@dataclass
class _Conductor(_Rect):
    name: str = ""
    ground: bool = False


@dataclass
class _Dielectric(_Rect):
    eps_r: float = 1.0
    tand: float = 0.0
    k_th: float = 0.3


class CrossSection:
    """Rectangular cross-section window filled with dielectrics and conductors.

    Parameters
    ----------
    width, height : float
        Size of the solution window in metres.  The origin is the lower-left
        corner.
    walls : dict, optional
        Boundary type per side, ``"pec"`` (grounded metal) or ``"pmc"``
        (open / symmetry, zero normal field).  Default: all four sides PEC,
        which models a shielded line; make the window large for open lines.
    sigma : float
        Conductor conductivity in S/m (used for losses only).
    """

    def __init__(self, width, height, walls=None, sigma=5.8e7):
        self.width = float(width)
        self.height = float(height)
        self.walls = {"left": "pec", "right": "pec", "bottom": "pec", "top": "pec"}
        if walls:
            for k, v in walls.items():
                if k not in self.walls or v not in ("pec", "pmc"):
                    raise ValueError(f"bad wall spec {k}={v}")
                self.walls[k] = v
        self.sigma = float(sigma)
        self.dielectrics: list[_Dielectric] = []
        self.conductors: list[_Conductor] = []

    # ------------------------------------------------------------------ build
    def add_dielectric(self, y0, y1, eps_r, tand=0.0, x0=None, x1=None, k_th=0.3):
        """Add a dielectric rectangle (full width by default).  Later
        rectangles override earlier ones where they overlap.  ``k_th`` is
        the thermal conductivity in W/(m K), used by :meth:`thermal`; set it
        to 0 for an air region."""
        x0 = 0.0 if x0 is None else x0
        x1 = self.width if x1 is None else x1
        self.dielectrics.append(_Dielectric(x0, x1, y0, y1, eps_r, tand, k_th))
        return self

    def add_trace(self, name, x_center, y_bottom, w, t=0.0):
        """Add a signal conductor of width ``w`` and thickness ``t`` (t = 0
        gives an infinitely thin strip)."""
        if any(c.name == name for c in self.conductors):
            raise ValueError(f"duplicate conductor name {name!r}")
        self.conductors.append(
            _Conductor(x_center - w / 2, x_center + w / 2, y_bottom, y_bottom + t, name, False))
        return self

    def add_ground(self, x0, x1, y0, y1):
        """Add a grounded conductor rectangle (plane, guard trace, ...)."""
        self.conductors.append(_Conductor(x0, x1, y0, y1, "gnd", True))
        return self

    @property
    def signals(self):
        return [c for c in self.conductors if not c.ground]

    # ------------------------------------------------------------------- mesh
    def _min_feature(self):
        ys = {0.0, self.height}
        xs = set()
        for r in self.conductors:
            ys.update((r.y0, r.y1))
            xs.update((r.x0, r.x1))
        for r in self.dielectrics:
            ys.update((r.y0, r.y1))
        dims = []
        for vals in (sorted(ys), sorted(xs)):
            d = np.diff(vals)
            d = d[d > 1e-12 * max(self.width, self.height)]
            if len(d):
                dims.append(d.min())
        return min(dims)

    def build_mesh(self, refine=1.0, h_edge=None, h_max=None, growth=None):
        """Create the graded mesh.

        ``refine`` = 1 gives roughly 0.2 % impedance accuracy; 2 is finer and
        slower, 0.5 is a quick look (about 0.5 %).
        """
        scale = max(self.width, self.height)
        tol = 1e-9 * scale
        dmin = self._min_feature()
        h_edge = dmin / (1000.0 * refine**2) if h_edge is None else h_edge
        h_if = dmin / (6.0 * refine)
        h_max = scale / (40.0 * refine) if h_max is None else h_max
        growth = 1.0 + 0.1 / refine if growth is None else growth
        xb = [(0.0, h_max), (self.width, h_max)]
        yb = [(0.0, h_max), (self.height, h_max)]
        for c in self.conductors:
            xb += [(c.x0, h_edge), (c.x1, h_edge)]
            yb += [(c.y0, h_edge), (c.y1, h_edge)]
        for d in self.dielectrics:
            xb += [(d.x0, h_if), (d.x1, h_if)]
            yb += [(d.y0, h_if), (d.y1, h_if)]
        clip = lambda pairs, hi: [(min(max(p, 0.0), hi), h) for p, h in pairs]
        x = graded_axis(merge_breaks(clip(xb, self.width), tol), h_max, growth)
        y = graded_axis(merge_breaks(clip(yb, self.height), tol), h_max, growth)
        mesh, _ = tensor_mesh(x, y)
        return mesh

    # ------------------------------------------------------------------ solve
    def solve(self, refine=1.0, mesh=None):
        """Run the field solution and return a :class:`fempcb.tline.TLine`."""
        sig = self.signals
        if not sig:
            raise ValueError("no signal conductor defined")
        if mesh is None:
            mesh = self.build_mesh(refine)
        tol = 1e-9 * max(self.width, self.height)
        px, py = mesh.nodes[:, 0], mesh.nodes[:, 1]

        # conductor id per node: -1 free, 0 ground, k>=1 signal k
        cid = -np.ones(mesh.n_nodes, dtype=np.int64)
        w = self.walls
        if w["left"] == "pec":
            cid[px < tol] = 0
        if w["right"] == "pec":
            cid[px > self.width - tol] = 0
        if w["bottom"] == "pec":
            cid[py < tol] = 0
        if w["top"] == "pec":
            cid[py > self.height - tol] = 0

        def inside(r):
            return ((px >= r.x0 - tol) & (px <= r.x1 + tol)
                    & (py >= r.y0 - tol) & (py <= r.y1 + tol))

        for c in self.conductors:
            if c.ground:
                cid[inside(c)] = 0
        for k, c in enumerate(sig, start=1):
            m = inside(c)
            if np.any(cid[m] > 0):
                raise ValueError(f"conductor {c.name!r} overlaps another signal conductor")
            cid[m] = k
        if not np.any(cid == 0):
            raise ValueError("no ground reference: need a PEC wall or a ground conductor")

        # material per triangle
        cx, cy = mesh.centroid[:, 0], mesh.centroid[:, 1]
        eps = np.ones(mesh.n_tris)
        tand = np.zeros(mesh.n_tris)
        for d in self.dielectrics:
            m = (cx > d.x0) & (cx < d.x1) & (cy > d.y0) & (cy < d.y1)
            eps[m] = d.eps_r
            tand[m] = d.tand

        fixed = np.flatnonzero(cid >= 0)
        n_sig = len(sig)
        values = (cid[fixed][:, None] == np.arange(1, n_sig + 1)[None, :]).astype(float)
        zero = np.zeros((mesh.n_nodes, n_sig))

        K0 = fem.stiffness(mesh, EPS0)
        U0 = fem.solve(K0, zero, fixed, values)
        cap0 = U0.T @ (K0 @ U0)
        homogeneous = np.all(eps == eps[0])
        if homogeneous:
            U = U0
            cap = cap0 * eps[0]
        else:
            K = fem.stiffness(mesh, EPS0 * eps)
            U = fem.solve(K, zero, fixed, values)
            cap = U.T @ (K @ U)
        cap = 0.5 * (cap + cap.T)
        cap0 = 0.5 * (cap0 + cap0.T)
        ind = np.linalg.inv(cap0) / C0**2

        # dielectric loss: G = omega * g_over_w
        if np.any(tand > 0):
            K2 = fem.stiffness(mesh, EPS0 * eps * tand)
            g_over_w = U.T @ (K2 @ U)
            g_over_w = 0.5 * (g_over_w + g_over_w.T)
        else:
            g_over_w = np.zeros((n_sig, n_sig))

        r_geom = self._surface_loss(mesh, cid, U0, cap0, tol)
        r_dc = np.array([1.0 / (self.sigma * (c.x1 - c.x0) * (c.y1 - c.y0))
                         if c.y1 > c.y0 else 0.0 for c in sig])
        return TLine(names=[c.name for c in sig], C=cap, C0=cap0, L=ind,
                     g_over_w=g_over_w, r_geom=r_geom, r_dc=r_dc, sigma=self.sigma,
                     mesh=mesh, potential=U, eps_tri=eps, xsection=self)

    def thermal(self, **kw):
        """Trace self-heating model; see :func:`fempcb.xthermal.solve_line_thermal`."""
        from .xthermal import solve_line_thermal
        return solve_line_thermal(self, **kw)

    @staticmethod
    def _surface_loss(mesh, cid, U0, cap0, tol):
        """Geometry factor of the skin-effect resistance matrix (units 1/m).

        R(f) = Rs(f) * r_geom, from the surface-current power integral
        P = Rs/2 * closed-integral |H_t|^2 dl with H_t = E_n / eta0 of the
        air-filled (TEM) solution.
        """
        gx, gy = mesh.grad_coeffs()
        ue = U0[mesh.tris]  # (nt, 3, m)
        ex = np.einsum("ti,tim->tm", gx, ue)
        ey = np.einsum("ti,tim->tm", gy, ue)
        ct = cid[mesh.tris]
        p = mesh.nodes[mesh.tris]
        n_sig = U0.shape[1]
        pv = np.zeros((n_sig, n_sig))
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            d = p[:, b, :] - p[:, a, :]
            on = (ct[:, a] >= 0) & (ct[:, a] == ct[:, b]) & (ct[:, c] != ct[:, a])
            for axis, en in ((0, ey), (1, ex)):  # edge along x -> normal field Ey
                m = on & (np.abs(d[:, 1 - axis]) < tol) & (np.abs(d[:, axis]) > tol)
                if np.any(m):
                    length = np.abs(d[m, axis])
                    e = en[m]
                    pv += (e * length[:, None]).T @ e
        pv /= ETA0**2
        m_inv = np.linalg.inv(C0 * cap0)  # V = m_inv @ I
        r = m_inv.T @ pv @ m_inv
        return 0.5 * (r + r.T)
