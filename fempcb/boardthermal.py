"""Layered steady-state thermal model of a real multilayer board.

Each copper layer is a conducting sheet on the raster grid whose in-plane
conductance follows the local copper coverage (a "copper map").  The
dielectric between two layers is a through-thickness conductance per cell,
raised where via barrels cross it.  Components inject heat under their
footprint, optionally through a two-resistor (junction-board, junction-case)
model.  Both faces convect and radiate; edges and mounting holes can be tied
to a chassis temperature.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from . import fem
from .layout.raster import Grid, raster_layer, raster_outline
from .mesh import tensor_mesh

SIGMA_SB = 5.670374419e-8
RHO_C_CU = 3.45e6        # volumetric heat capacity, J/m3/K
RHO_C_FR4 = 2.0e6
RHO_C_PART = 2.0e6


def natural_convection_h(delta_t=30.0, length=0.1):
    """Rule-of-thumb film coefficient of a vertical plate in still air,
    h = 1.42 (dT / L)^0.25 in W/m2/K (simplified laminar correlation)."""
    return 1.42 * (max(delta_t, 1.0) / length) ** 0.25


def forced_convection_h(velocity, length=0.1):
    """Laminar flat-plate average film coefficient for air at speed
    ``velocity`` (m/s) along a plate of ``length`` (m)."""
    nu, k_air, pr = 1.6e-5, 0.027, 0.71
    re = velocity * length / nu
    return 0.664 * re**0.5 * pr ** (1.0 / 3.0) * k_air / length


@dataclass
class ComponentTemp:
    ref: str
    power: float
    board: float            # mean board temperature under the part, C
    case: float
    junction: float
    limit: float = None

    @property
    def ok(self):
        return self.limit is None or self.junction <= self.limit


@dataclass
class ThermalMapResult:
    grid: Grid = field(repr=False)
    layers: list
    temperature: dict = field(repr=False)     # layer -> (nx+1, ny+1), NaN off-board
    components: list
    power_in: float
    power_convected: float
    power_radiated: float
    power_to_sinks: float
    t_amb: float
    iterations: int = 1
    warnings: list = field(default_factory=list)
    history: dict = field(default=None, repr=False)   # transient runs: time, board_max, parts

    def time_to(self, fraction=0.9, ref=None, final=None):
        """Time at which the hottest board point (or a part) has made
        ``fraction`` of its way from the start to ``final`` (the steady
        value; default: where the run ended, which is only the same thing
        when the run was long enough); None if not reached."""
        h = self.history
        y = np.array(h["parts"][ref] if ref else h["board_max"])
        t = np.array(h["time"])
        end = y[-1] if final is None else float(final)
        level = y[0] + fraction * (end - y[0])
        k = np.flatnonzero(y >= level if end >= y[0] else y <= level)
        if not len(k) or k[0] == 0:
            return None
        i = k[0]
        return float(t[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (t[i] - t[i - 1]))

    @property
    def t_max(self):
        return max(float(np.nanmax(t)) for t in self.temperature.values())

    @property
    def t_min(self):
        return min(float(np.nanmin(t)) for t in self.temperature.values())

    @property
    def hottest(self):
        return max(self.components, key=lambda c: c.junction) if self.components else None

    def summary(self):
        out = [f"board {self.t_min:.1f} .. {self.t_max:.1f} C (ambient {self.t_amb:.1f} C), "
               f"pitch {self.grid.pitch * 1e3:.2f} mm, {len(self.layers)} layers",
               f"  heat in {self.power_in:.3f} W = convection {self.power_convected:.3f} W"
               f" + radiation {self.power_radiated:.3f} W + chassis {self.power_to_sinks:.3f} W"]
        for c in sorted(self.components, key=lambda q: -q.junction)[:12]:
            flag = "" if c.ok else f"  OVER LIMIT {c.limit:.0f} C"
            out.append(f"  {c.ref:<8} {c.power:6.2f} W  board {c.board:6.1f} C  case {c.case:6.1f} C"
                       f"  junction {c.junction:6.1f} C{flag}")
        out += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(out)


class ThermalAnalysis:
    """Board temperature from a :class:`fempcb.layout.Layout`.

    Parameters
    ----------
    pitch : float, optional
        Raster pitch (default: about 40 000 cells over the board).
    h_top, h_bot : float
        Convection coefficients of the two faces in W/m2/K.
    emissivity : float
        Surface emissivity for radiation to ambient (0 disables).
    k_dielectric, k_copper : float
        Thermal conductivities in W/m/K.
    """

    def __init__(self, layout, pitch=None, h_top=10.0, h_bot=10.0, t_amb=25.0,
                 emissivity=0.0, k_dielectric=0.3, k_copper=390.0, plating=25e-6):
        self.layout = layout
        if pitch is None:
            x0, y0, x1, y1 = layout.bbox
            pitch = max(0.2e-3, np.ceil(np.sqrt((x1 - x0) * (y1 - y0) / 40_000) / 0.05e-3) * 0.05e-3)
        self.pitch = float(pitch)
        from .pdn import _check_pitch
        _check_pitch(layout, self.pitch)
        self.h_top, self.h_bot = float(h_top), float(h_bot)
        self.t_amb = float(t_amb)
        self.emissivity = float(emissivity)
        self.k_d, self.k_cu = float(k_dielectric), float(k_copper)
        self.plating = plating
        self.parts = {}
        self.heatsinks = {}                 # ref -> case-to-air resistance of its heat sink, K/W
        self.edges = []
        self.mounts = []
        self.joule = []
        self._model = None
        self._lu = None

    # ---------------------------------------------------------------- setup
    def set_power(self, ref, power, theta_jb=None, theta_jc=None, limit=None, theta_sa=None):
        """Dissipation of a component.  With ``theta_jb`` (and optionally
        ``theta_jc``) in K/W the junction is a separate node; otherwise the
        heat goes straight into the board under the footprint.  ``theta_sa``
        is a heat sink on the case: its resistance to the air in K/W,
        interface included, in place of the bare case surface."""
        if ref not in self.layout.components:
            raise KeyError(f"no component {ref!r}")
        if theta_sa is not None:
            if theta_jb is None:
                raise ValueError(f"{ref}: a heat sink (theta_sa) needs theta_jb, and theta_jc if the case "
                                 "resistance matters")
            theta_jc = theta_jc or 0.0
            self.heatsinks[ref] = float(theta_sa)
        else:
            self.heatsinks.pop(ref, None)
        self.parts[ref] = (float(power), theta_jb, theta_jc, limit)
        return self

    def add_edge_sink(self, side, temperature, r_per_length=0.0):
        """Tie a board edge (``"left"``, ``"right"``, ``"top"``, ``"bottom"``)
        to a chassis at ``temperature`` through a wedge-lock style contact of
        ``r_per_length`` K*m/W (0 = perfect contact)."""
        if side not in ("left", "right", "top", "bottom"):
            raise ValueError(f"bad edge {side!r}")
        self.edges.append((side, float(temperature), float(r_per_length)))
        return self

    def add_mount(self, x, y, temperature, resistance=1.0, radius=3e-3):
        """A screw or standoff at (x, y) to a chassis at ``temperature``
        through ``resistance`` K/W."""
        self.mounts.append((float(x), float(y), float(temperature), float(resistance), float(radius)))
        return self

    def add_joule(self, dc_result):
        """Add the copper loss map of a :class:`fempcb.pdn.DCNetResult`."""
        self.joule.append(dc_result)
        return self

    def clear_joule(self):
        self.joule = []
        return self

    # ---------------------------------------------------------------- model
    def _build(self):
        if self._model is not None:
            return self._model
        lay = self.layout
        grid = Grid.for_layout(lay, self.pitch)
        board = raster_outline(lay, grid)
        if not board.any():
            raise ValueError("board outline is empty at this pitch")
        mesh, tri_cell = tensor_mesh(grid.xn, grid.yn, board)
        ci, cj = tri_cell[:, 0], tri_cell[:, 1]
        used = np.zeros((grid.nx + 1, grid.ny + 1), dtype=bool)
        used[:-1, :-1] |= board
        used[1:, :-1] |= board
        used[:-1, 1:] |= board
        used[1:, 1:] |= board
        ids = -np.ones(used.shape, dtype=np.int64)
        ids[used] = np.arange(used.sum())

        copper = lay.copper_layers
        stack = [l for l in lay.stackup if l.kind != "mask"]
        idx = [k for k, l in enumerate(stack) if l.kind == "copper"]
        gaps = []            # dielectric thickness between consecutive copper layers
        for a, b in zip(idx[:-1], idx[1:]):
            gaps.append(sum(l.thickness for l in stack[a + 1:b]) or 1e-6)
        fills = {name: raster_layer(lay, name, grid) for name in copper}

        # via barrel copper area per cell, for each dielectric gap
        a_cell = grid.pitch**2
        barrel = [np.zeros((grid.nx, grid.ny)) for _ in gaps]
        holes = [(v.x, v.y, v.drill, lay.layers_between(*v.layers)) for v in lay.vias]
        holes += [(p.x, p.y, p.drill, p.layers) for p in lay.pads if p.drill > 0 and len(p.layers) > 1]
        for x, y, drill, span in holes:
            if not (grid.x0 <= x <= grid.extent[1] and grid.y0 <= y <= grid.extent[3]):
                continue
            i, j = grid.cell(x, y)
            area = np.pi * max(drill - self.plating, self.plating) * self.plating
            ks = sorted(copper.index(l) for l in span)
            for g in range(ks[0], ks[-1]):
                barrel[g][i, j] += area

        blocks, couple, caps, sheets = [], [], [], []
        for k, name in enumerate(copper):
            t_cu = lay.layer(name).thickness
            f = fills[name][ci, cj]
            t_d = 0.5 * (gaps[k - 1] if k > 0 else 0.0) + 0.5 * (gaps[k] if k < len(gaps) else 0.0)
            g = self.k_cu * t_cu * f + self.k_d * (t_cu * (1.0 - f) + t_d)
            blocks.append(fem.stiffness(mesh, g))
            sheets.append(fem.load(mesh, g))               # how well each node of the layer spreads heat
            caps.append(fem.load(mesh, RHO_C_CU * t_cu * f + RHO_C_FR4 * (t_cu * (1.0 - f) + t_d)))   # J/K per node
        self._caps = np.concatenate(caps)
        self._sheets = np.array(sheets)
        for g, gap in enumerate(gaps):
            frac = np.minimum(barrel[g] / a_cell, 0.5)[ci, cj]
            kz = self.k_d * (1.0 - frac) + self.k_cu * frac
            couple.append(fem.load(mesh, kz / gap))        # W/K per node
        self._model = (grid, board, mesh, tri_cell, ids, copper, fills, blocks, couple)
        return self._model

    def _footprint_weights(self, mesh, grid, bbox):
        cx, cy = mesh.centroid[:, 0], mesh.centroid[:, 1]
        x0, y0, x1, y1 = bbox
        inside = (cx > x0) & (cx < x1) & (cy > y0) & (cy < y1)
        if not inside.any():
            d = (cx - 0.5 * (x0 + x1)) ** 2 + (cy - 0.5 * (y0 + y1)) ** 2
            inside = d <= d.min() * 1.0001
        w = fem.load(mesh, inside.astype(float))
        return w / w.sum(), inside

    # ---------------------------------------------------------------- solve
    def solve_transient(self, t_end, dt=None, steps=80, t_start=None):
        """Warm-up from ``t_start`` (default ambient) with the powers switched
        on at t = 0, by backward Euler.  Returns the state at ``t_end``; the
        result's ``history`` holds the time axis, the hottest board
        temperature and each junction against time."""
        dt = float(dt or t_end / steps)
        return self.solve(_transient=(float(t_end), dt, t_start))

    def solve(self, max_iter=60, tol=0.01, _transient=None):
        """Solve the temperature field (iterating when radiation is on)."""
        lay = self.layout
        grid, board, mesh, tri_cell, ids, copper, fills, blocks, couple = self._build()
        m, nl = mesh.n_nodes, len(copper)
        top, bot = 0, (nl - 1) * m
        warnings = []

        parts = []
        h_top = np.full(mesh.n_tris, self.h_top)
        h_bot = np.full(mesh.n_tris, self.h_bot)
        for ref, (power, tjb, tjc, limit) in self.parts.items():
            comp = lay.components[ref]
            if comp.bbox is None:
                raise ValueError(f"component {ref} has no footprint outline")
            w, inside = self._footprint_weights(mesh, grid, comp.bbox)
            off = top if comp.side == "top" else bot
            area = (comp.bbox[2] - comp.bbox[0]) * (comp.bbox[3] - comp.bbox[1])
            nx0, ny0 = mesh.nodes[:, 0].min(), mesh.nodes[:, 1].min()
            nx1, ny1 = mesh.nodes[:, 0].max(), mesh.nodes[:, 1].max()
            on = (max(0.0, min(comp.bbox[2], nx1) - max(comp.bbox[0], nx0))
                  * max(0.0, min(comp.bbox[3], ny1) - max(comp.bbox[1], ny0)))
            if area > 0 and on < 0.5 * area and power > 0:
                warnings.append(f"{ref}: {'all' if on == 0 else 'most'} of its outline lies off the board, its "
                                f"{power:g} W goes into the board edge nearest to it")
            if tjb is not None:                      # the case convects instead of the board under it
                (h_top if comp.side == "top" else h_bot)[inside] = 0.0
            parts.append((ref, power, tjb, tjc, limit, w, off, area, comp.side))

        n_extra = sum(1 for p in parts if p[2] is not None)
        n = nl * m + n_extra
        rows, cols, vals = [], [], []
        diag = np.zeros(n)
        rhs = np.zeros(n)

        def link(a, b, g):
            rows.extend([a, b, a, b])
            cols.extend([a, b, b, a])
            vals.extend([g, g, -g, -g])

        for g, d in enumerate(couple):               # layer-to-layer conduction
            a = np.arange(m) + g * m
            link(a, a + m, d)

        # Joule heat from DC results, resampled to this grid
        p_joule = 0.0
        for res in self.joule:
            for name, pd in res.power_density.items():
                k = copper.index(name)
                gi, gj = np.nonzero(pd > 0)
                watts = pd[gi, gj] * res.grid.pitch**2
                xs = res.grid.x0 + (gi + 0.5) * res.grid.pitch
                ys = res.grid.y0 + (gj + 0.5) * res.grid.pitch
                ii = np.clip(np.round((xs - grid.x0) / grid.pitch).astype(int), 0, grid.nx)
                jj = np.clip(np.round((ys - grid.y0) / grid.pitch).astype(int), 0, grid.ny)
                node = ids[ii, jj]
                ok = node >= 0
                np.add.at(rhs, node[ok] + k * m, watts[ok])
                p_joule += float(watts[ok].sum())

        # chassis contacts
        # a contact presses on the copper that is there: its conductance is shared
        # between the layers in proportion to what each can carry away at that place
        sink_g = np.zeros(n)
        sink_gt = np.zeros(n)                        # sum of conductance x temperature, contacts may overlap
        sheets = self._sheets
        xs, ys = mesh.nodes[:, 0], mesh.nodes[:, 1]
        bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
        for side, temp, r_len in self.edges:
            sel = {"left": xs <= bx0 + 1e-9, "right": xs >= bx1 - 1e-9,
                   "bottom": ys <= by0 + 1e-9, "top": ys >= by1 - 1e-9}[side]
            nodes = np.flatnonzero(sel)
            if len(nodes) == 0:
                continue
            along = ys[nodes] if side in ("left", "right") else xs[nodes]
            length = np.full(len(nodes), grid.pitch)
            if len(nodes) > 1:                       # the two end nodes stand for half a pitch each
                length[[int(np.argmin(along)), int(np.argmax(along))]] *= 0.5
            g_node = length / max(r_len, 1e-6 * grid.pitch)
            share = sheets[:, nodes] / sheets[:, nodes].sum(axis=0)
            for k in range(nl):
                sink_g[nodes + k * m] += g_node * share[k]
                sink_gt[nodes + k * m] += g_node * share[k] * temp
        for x, y, temp, res, radius in self.mounts:
            nodes = np.flatnonzero((xs - x) ** 2 + (ys - y) ** 2 <= max(radius, grid.pitch) ** 2)
            if len(nodes) == 0:
                warnings.append(f"mount at ({x * 1e3:.1f}, {y * 1e3:.1f}) mm is off the board")
                continue
            share = sheets[:, nodes] / sheets[:, nodes].sum()
            for k in range(nl):
                sink_g[nodes + k * m] += share[k] / res
                sink_gt[nodes + k * m] += share[k] / res * temp

        # components
        extra = nl * m
        part_nodes = []
        for ref, power, tjb, tjc, limit, w, off, area, side in parts:
            if tjb is None:
                rhs[off:off + m] += power * w
                part_nodes.append(None)
                continue
            jn = extra
            extra += 1
            nz = np.flatnonzero(w)
            link(np.full(len(nz), jn), nz + off, w[nz] / tjb)
            rhs[jn] += power
            if tjc is not None:
                h_face = self.h_top if side == "top" else self.h_bot
                theta_ca = self.heatsinks[ref] if ref in self.heatsinks else 1.0 / max(h_face * area, 1e-12)
                g_amb = 1.0 / (tjc + theta_ca)
                diag[jn] += g_amb
                rhs[jn] += g_amb * self.t_amb
            part_nodes.append(jn)

        K = sp.block_diag(blocks + ([sp.csr_matrix((n_extra, n_extra))] if n_extra else []), format="csr")
        conv_top = fem.load(mesh, h_top)
        conv_bot = fem.load(mesh, h_bot)
        area_node = fem.load(mesh, 1.0)

        # Radiation is linearised about a surface 20 K above ambient and kept in
        # the matrix; the difference to the true T^4 law goes to the right-hand
        # side, so one factorisation serves every iteration (and every call
        # with the same boundary conditions, e.g. electro-thermal loops).
        ta = self.t_amb + 273.15
        if self.emissivity > 0:
            ts0 = ta + 20.0
            h0 = self.emissivity * SIGMA_SB * (ts0**2 + ta**2) * (ts0 + ta)
        else:
            h0 = 0.0
        film = np.zeros(n)
        film[top:top + m] += conv_top + h0 * area_node
        film[bot:bot + m] += conv_bot + h0 * area_node
        d = diag + film + sink_g
        r0 = rhs + film * self.t_amb + sink_gt
        key = (repr(self.parts), repr(self.heatsinks), repr(self.edges), repr(self.mounts), self.h_top, self.h_bot,
               self.emissivity, self.t_amb)
        if True:                                             # the matrix is cheap, its factors are kept
            A = (K + sp.coo_matrix((np.concatenate([np.atleast_1d(v) for v in vals]) if vals else [],
                                    (np.concatenate([np.atleast_1d(v) for v in rows]) if rows else [],
                                     np.concatenate([np.atleast_1d(v) for v in cols]) if cols else [])),
                                   shape=(n, n)).tocsr() + sp.diags(d)).tocsr()
            if _transient is None and (self._lu is None or self._lu[0] != key):
                self._lu = (key, fem.factor(A))
        area2 = np.concatenate([area_node, area_node])
        history = None
        if _transient is not None:
            t_end, dt, t_start = _transient
            cap = np.zeros(n)
            cap[:nl * m] = self._caps
            for p, jn in zip(parts, part_nodes):
                if jn is not None:
                    cap[jn] = RHO_C_PART * p[7] * 1e-3            # a 1 mm slab over the footprint
            # first step backward Euler, then the second-order backward formula (BDF2):
            # (3 T[n+1] - 4 T[n] + T[n-1]) / (2 dt), which keeps the curve honest at ~100 steps
            lu_t = fem.factor((A + sp.diags(cap / dt)).tocsr())
            lu_2 = fem.factor((A + sp.diags(1.5 * cap / dt)).tocsr()) if t_end / dt >= 1.5 else None
            before = None
            temp = np.full(n, self.t_amb if t_start is None else float(t_start))
            n_steps = max(1, int(round(t_end / dt)))
            history = {"time": [0.0], "board_max": [float(temp[:nl * m].max())],
                       "parts": {p[0]: [float(temp[jn]) if jn is not None else float(p[5] @ temp[p[6]:p[6] + m])]
                                 for p, jn in zip(parts, part_nodes)}}
            h_rad = np.full(2 * m, h0)
            for step in range(1, n_steps + 1):
                second = before is not None and lu_2 is not None
                r = r0 + cap / dt * ((2.0 * temp - 0.5 * before) if second else temp)
                if self.emissivity > 0:
                    surf = np.concatenate([temp[top:top + m], temp[bot:bot + m]])
                    h_rad = self.emissivity * SIGMA_SB * ((surf + 273.15)**2 + ta**2) * (surf + 273.15 + ta)
                    corr = (h0 - h_rad) * area2 * (surf - self.t_amb)
                    r[top:top + m] += corr[:m]
                    r[bot:bot + m] += corr[m:]
                before, temp = temp, (lu_2 if second else lu_t).solve(r)
                history["time"].append(step * dt)
                history["board_max"].append(float(temp[:nl * m].max()))
                for p, jn in zip(parts, part_nodes):
                    history["parts"][p[0]].append(float(temp[jn]) if jn is not None
                                                  else float(p[5] @ temp[p[6]:p[6] + m]))
            max_iter = 0
        else:
            lu = self._lu[1]
            temp = np.full(n, self.t_amb)
            h_rad = np.full(2 * m, h0)
        iterations, change, last = 0, 0.0, np.inf
        h_lin = np.full(2 * m, h0)                           # radiation coefficient that sits in the matrix
        for iterations in range(1, max_iter + 1):
            r = r0.copy()
            if self.emissivity > 0:
                surf = np.concatenate([temp[top:top + m], temp[bot:bot + m]])
                corr = (h_lin - h0) * area2 * self.t_amb + (h_lin - h_rad) * area2 * (surf - self.t_amb)
                r[top:top + m] += corr[:m]
                r[bot:bot + m] += corr[m:]
            new = lu.solve(r)
            change = float(np.abs(new - temp).max())
            temp = new
            if self.emissivity <= 0:
                break
            surf = np.maximum(np.concatenate([temp[top:top + m], temp[bot:bot + m]]) + 273.15, 1.0)
            h_new = self.emissivity * SIGMA_SB * (surf**2 + ta**2) * (surf + ta)
            if change < tol:
                break
            if change > 0.5 * last or iterations % 6 == 0:
                # The lagged correction only converges while the true coefficient stays near the
                # one in the matrix (a hot board, or radiation alone, leaves that range): put the
                # current one into the matrix and factor again.
                h_rad = 0.5 * (h_rad + h_new) if change > last else h_new
                extra = np.zeros(n)
                extra[top:top + m] = (h_rad[:m] - h0) * area_node
                extra[bot:bot + m] = (h_rad[m:] - h0) * area_node
                lu = fem.factor((A + sp.diags(extra)).tocsr())
                h_lin = h_rad.copy()
                last = np.inf
            else:
                h_rad = h_new
                last = change
        if self.emissivity > 0 and _transient is None and change >= tol:
            warnings.append(f"the radiation iteration stopped {change:.2g} K from convergence after {iterations} "
                            "passes: the temperatures are not reliable")

        res_t = {}
        for k, name in enumerate(copper):
            tt = np.full(ids.shape, np.nan)
            tt[ids >= 0] = temp[k * m:(k + 1) * m][ids[ids >= 0]]
            res_t[name] = tt
        comps = []
        for (ref, power, tjb, tjc, limit, w, off, area, side), jn in zip(parts, part_nodes):
            t_board = float(w @ temp[off:off + m])
            if jn is None:
                t_hot = float(np.max(temp[off:off + m][w > 0]))
                comps.append(ComponentTemp(ref, power, t_board, t_hot, t_hot, limit))
            else:
                tj = float(temp[jn])
                if tjc is not None:
                    h_face = self.h_top if side == "top" else self.h_bot
                    theta_ca = self.heatsinks[ref] if ref in self.heatsinks else 1.0 / max(h_face * area, 1e-12)
                    t_case = tj - (tj - self.t_amb) * tjc / (tjc + theta_ca)
                else:
                    t_case = tj
                comps.append(ComponentTemp(ref, power, t_board, t_case, tj, limit))

        p_conv = float(conv_top @ (temp[top:top + m] - self.t_amb) + conv_bot @ (temp[bot:bot + m] - self.t_amb))
        p_conv += float(np.sum(diag * (temp - self.t_amb)))        # through component cases
        p_rad = float(np.sum(h_rad[:m] * area_node * (temp[top:top + m] - self.t_amb))
                      + np.sum(h_rad[m:] * area_node * (temp[bot:bot + m] - self.t_amb)))
        p_sink = float(np.sum(sink_g * temp - sink_gt))
        p_in = sum(p[1] for p in parts) + p_joule
        return ThermalMapResult(grid=grid, layers=copper, temperature=res_t, components=comps,
                                power_in=p_in, power_convected=p_conv, power_radiated=p_rad,
                                power_to_sinks=p_sink, t_amb=self.t_amb, iterations=iterations,
                                warnings=warnings, history=history)

    def layer_scale(self, result, dc_grid, alpha=0.00393, t_ref=20.0):
        """Conductivity multipliers on a DC grid, relative to copper at ``t_ref``:
        (1 + alpha (t_ref - 20)) / (1 + alpha (T - 20))."""
        out = {}
        g = result.grid
        xi = np.clip(np.round((dc_grid.xc - g.x0) / g.pitch).astype(int), 0, g.nx)
        yj = np.clip(np.round((dc_grid.yc - g.y0) / g.pitch).astype(int), 0, g.ny)
        for name, tt in result.temperature.items():
            t = tt[np.ix_(xi, yj)]
            t = np.where(np.isnan(t), self.t_amb, t)
            out[name] = (1.0 + alpha * (t_ref - 20.0)) / (1.0 + alpha * (t - 20.0))
        return out


def board_properties(layout, pitch=None, k_copper=390.0, k_dielectric=0.3, plating=25e-6):
    """The board as a compact block for an airflow (CFD) model: copper
    coverage and in-plane conductivity of each layer, and the conductivity of
    the whole board along and through it.

    In the plane the layers conduct side by side (thickness-weighted mean);
    through the board they are in series, with the via barrels as a parallel
    path.  Returns a dict with ``layers`` (name, kind, thickness, coverage,
    k_inplane), ``thickness``, ``area``, ``k_inplane``, ``k_through``,
    ``k_through_no_vias`` and ``via_copper_fraction``; SI units.
    """
    from .pdn import auto_pitch
    grid = Grid.for_layout(layout, pitch or auto_pitch(layout))
    board = raster_outline(layout, grid)
    if not board.any():
        raise ValueError("board outline is empty at this pitch")
    area = float(board.sum()) * grid.pitch ** 2
    layers = []
    for l in layout.stackup:
        if l.kind == "copper":
            f = float(raster_layer(layout, l.name, grid)[board].mean())
            k = k_copper * f + k_dielectric * (1.0 - f)
        elif l.kind == "dielectric":
            f, k = 0.0, k_dielectric
        else:
            continue
        layers.append({"name": l.name, "kind": l.kind, "thickness": l.thickness, "coverage": f, "k_inplane": k})
    t = sum(q["thickness"] for q in layers)
    k_in = sum(q["k_inplane"] * q["thickness"] for q in layers) / t
    k_series = t / sum(q["thickness"] / q["k_inplane"] for q in layers)
    barrels = sum(np.pi * max(v.drill - plating, plating) * plating for v in layout.vias if v.drill > 0)
    barrels += sum(np.pi * max(p.drill - plating, plating) * plating for p in layout.pads if p.drill > 0)
    phi = min(barrels / area, 0.5)
    return {"layers": layers, "thickness": t, "area": area, "k_inplane": k_in,
            "k_through": k_series * (1.0 - phi) + k_copper * phi, "k_through_no_vias": k_series,
            "via_copper_fraction": phi, "pitch": grid.pitch}


def solve_board_electrothermal(dc_analyses, thermal, tol=0.05, max_iter=25):
    """Iterate DC drop and temperature until they agree.

    ``dc_analyses`` is a list of :class:`fempcb.pdn.DCAnalysis` on the same
    layout as ``thermal``.  Returns ``(dc_results, thermal_result, iterations)``.
    """
    scale = [None] * len(dc_analyses)
    last = None
    for it in range(1, max_iter + 1):
        results = [a.solve(sigma_scale=s) for a, s in zip(dc_analyses, scale)]
        thermal.clear_joule()
        for r in results:
            thermal.add_joule(r)
        rt = thermal.solve()
        scale = [thermal.layer_scale(rt, r.grid, a.alpha, a.temperature) for a, r in zip(dc_analyses, results)]
        if last is not None and abs(rt.t_max - last) < tol:
            return results, rt, it
        if rt.t_max > 1000.0:
            break
        last = rt.t_max
    raise RuntimeError("electro-thermal iteration did not converge (thermal runaway?)")
