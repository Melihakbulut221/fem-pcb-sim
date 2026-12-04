"""DC voltage drop of a power net on a real multilayer layout.

Every copper layer of the net is a conducting sheet meshed on the raster
grid; via barrels and plated holes are resistors that tie the layers
together.  Sources (regulator pins) hold a voltage, optionally behind a
series resistance; sinks (load pins) draw a current.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import fem
from .layout.raster import Grid, raster_layer
from .mesh import tensor_mesh

RHO_CU_20 = 1.0 / 5.8e7


def _check_pitch(layout, pitch, most=4_000_000):
    """Refuse a raster nobody can solve instead of running out of memory."""
    x0, y0, x1, y1 = layout.bbox
    cells = (x1 - x0) * (y1 - y0) / pitch ** 2 if pitch > 0 else float("inf")
    if not cells <= most:
        least = np.sqrt((x1 - x0) * (y1 - y0) / most)
        raise ValueError(f"a pitch of {pitch * 1e3:g} mm is too fine for this board "
                         f"(use at least {np.ceil(least * 1e5) / 100:g} mm)")


def auto_pitch(layout, max_cells=160_000, finest=0.1e-3):
    """Grid pitch that keeps one layer under ``max_cells`` cells."""
    x0, y0, x1, y1 = layout.bbox
    p = np.sqrt((x1 - x0) * (y1 - y0) / max_cells)
    return float(max(finest, np.ceil(p / 0.05e-3) * 0.05e-3))


@dataclass
class ViaCurrent:
    x: float
    y: float
    current: float          # largest current in any section of the barrel, A
    drill: float
    kind: str               # "via" or "pad"
    name: str = ""


@dataclass
class DCNetResult:
    net: str
    grid: Grid = field(repr=False)
    layers: list
    voltage: dict = field(repr=False)          # layer -> (nx+1, ny+1), NaN off-copper
    current_density: dict = field(repr=False)  # layer -> (nx, ny) A/m^2 in the copper
    power_density: dict = field(repr=False)    # layer -> (nx, ny) W/m^2 of board
    source_current: dict
    source_voltage: dict
    sink_voltage: dict                         # name -> (mean, min)
    sink_current: dict
    vias: list = field(repr=False)
    power: float
    power_vias: float
    warnings: list
    open_sinks: list = field(default_factory=list)   # loads with no copper path to a source
    nominal: float = None                      # voltage the drop is rated against (return paths: the rail's)
    return_of: str = None                      # set when this is the ground return of a rail

    @property
    def v_nom(self):
        return self.nominal or self.v_max

    @property
    def v_max(self):
        return max(self.source_voltage.values())

    @property
    def worst_sink(self):
        if not self.sink_voltage:
            return None, self.v_max
        name = min(self.sink_voltage, key=lambda k: self.sink_voltage[k][1])
        return name, self.sink_voltage[name][1]

    @property
    def j_peak(self):
        """Largest cell value; pad corners are singular, so this grows with
        mesh refinement.  Use :attr:`j_max` for limits."""
        return max(float(np.nanmax(j)) for j in self.current_density.values())

    def j_smooth(self, layer, window=1e-3):
        """Current density averaged over a ``window`` wide square of copper."""
        from scipy.ndimage import uniform_filter
        j = self.current_density[layer]
        ok = ~np.isnan(j)
        size = max(1, int(round(window / self.grid.pitch)))
        num = uniform_filter(np.where(ok, j, 0.0), size=size, mode="constant")
        den = uniform_filter(ok.astype(float), size=size, mode="constant")
        out = np.full(j.shape, np.nan)
        out[ok] = num[ok] / den[ok]
        return out

    @property
    def j_max(self):
        """Peak current density averaged over 1 mm of copper, A/m2."""
        return max(float(np.nanmax(self.j_smooth(l))) for l in self.layers)

    def j_max_location(self):
        best = (0.0, None, 0.0, 0.0)
        for l in self.layers:
            j = self.j_smooth(l)
            k = np.unravel_index(np.nanargmax(j), j.shape)
            if j[k] > best[0]:
                best = (float(j[k]), l, self.grid.xc[k[0]], self.grid.yc[k[1]])
        return best

    @property
    def via_max(self):
        return max((v.current for v in self.vias), default=0.0)

    def summary(self):
        out = [f"net {self.net}: {len(self.layers)} layers with copper, pitch {self.grid.pitch * 1e3:.2f} mm"]
        for k, v in self.source_current.items():
            out.append(f"  source {k}: {self.source_voltage[k]:.4f} V, delivers {v:.3f} A")
        for k, (mean, low) in self.sink_voltage.items():
            drop = self.v_max - low
            out.append(f"  sink   {k}: {self.sink_current[k]:.3f} A at {low:.4f} V "
                       f"(drop {drop * 1e3:.1f} mV"
                       + (f", {100 * drop / self.v_nom:.2f} %)" if self.v_nom else ")"))
        out.append(f"  copper loss {self.power * 1e3:.1f} mW, of which vias {self.power_vias * 1e3:.1f} mW")
        out.append(f"  peak current density {self.j_max * 1e-6:.1f} A/mm2 (1 mm average), "
                   f"busiest via {self.via_max:.2f} A ({len(self.vias)} vias and plated holes)")
        out += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(out)


class DCAnalysis:
    """DC drop of one net of a :class:`fempcb.layout.Layout`.

    Parameters
    ----------
    pitch : float, optional
        Raster pitch in metres (default: chosen from the board size).
    plating : float
        Barrel plating thickness of vias and plated holes.
    temperature : float
        Copper temperature in C, used for the resistivity.
    """

    def __init__(self, layout, net, pitch=None, plating=25e-6, temperature=20.0, alpha=0.00393):
        if net not in layout.nets:
            raise KeyError(f"net {net!r} is not in the layout")
        self.layout = layout
        self.net = net
        self.pitch = pitch or auto_pitch(layout)
        _check_pitch(layout, self.pitch)
        self.plating = plating
        self.temperature = float(temperature)       # the copper temperature self.sigma stands for
        self.sigma = 1.0 / (RHO_CU_20 * (1.0 + alpha * (temperature - 20.0)))
        self.alpha = alpha
        self.sources = {}
        self.sinks = {}
        self._model = None

    def add_source(self, pads, voltage, r_series=0.0, name=None):
        """Regulator output on the pads named by ``pads`` (``"U1"``,
        ``"U1.3"``, ``"J1.1,2"``); the pads are tied together."""
        found = self.layout.find_pads(pads, self.net)
        self.sources[name or pads] = (found, float(voltage), float(r_series))
        return self

    def add_sink(self, pads, current, name=None):
        """Load drawing ``current`` amperes, shared equally by the pads."""
        found = self.layout.find_pads(pads, self.net)
        self.sinks[name or pads] = (found, float(current))
        return self

    # ---------------------------------------------------------------- model
    def _build(self):
        if self._model is not None:
            return self._model
        lay = self.layout
        grid = Grid.for_layout(lay, self.pitch)
        xn, yn = grid.xn, grid.yn
        nny = grid.ny + 1
        layers, node_id, fills, meshes, tri_cells = [], {}, {}, [], {}
        offset = 0
        for name in lay.copper_layers:
            fill = raster_layer(lay, name, grid, self.net)
            active = fill > 0
            if not active.any():
                continue
            mesh, tri_cell = tensor_mesh(xn, yn, active)
            used = np.zeros((grid.nx + 1, nny), dtype=bool)
            used[:-1, :-1] |= active
            used[1:, :-1] |= active
            used[:-1, 1:] |= active
            used[1:, 1:] |= active
            ids = -np.ones((grid.nx + 1, nny), dtype=np.int64)
            ids[used] = offset + np.arange(used.sum())     # same order as np.unique in tensor_mesh
            layers.append(name)
            node_id[name], fills[name], tri_cells[name] = ids, fill, tri_cell
            meshes.append((name, mesh, offset))
            offset += mesh.n_nodes
        if not layers:
            raise ValueError(f"net {self.net!r} has no copper")
        self._model = (grid, layers, node_id, fills, meshes, tri_cells, offset)
        return self._model

    def _pad_nodes(self, pad, grid, node_id):
        """Global nodes covered by a pad on the layers where the net has copper."""
        mask = np.zeros((grid.nx, grid.ny))
        grid.paint_pad(mask, pad)
        cells = mask > 0
        if not cells.any():
            cells[grid.cell(pad.x, pad.y)] = True
        nodes = np.zeros((grid.nx + 1, grid.ny + 1), dtype=bool)
        nodes[:-1, :-1] |= cells
        nodes[1:, :-1] |= cells
        nodes[:-1, 1:] |= cells
        nodes[1:, 1:] |= cells
        out = []
        for layer in pad.layers:
            if layer in node_id:
                ids = node_id[layer][nodes]
                out.append(ids[ids >= 0])
        return np.unique(np.concatenate(out)) if out else np.array([], dtype=np.int64)

    def _node_near(self, ids, grid, x, y):
        i = int(np.clip(round((x - grid.x0) / grid.pitch), 0, grid.nx))
        j = int(np.clip(round((y - grid.y0) / grid.pitch), 0, grid.ny))
        if ids[i, j] >= 0:
            return ids[i, j]
        for r in (1, 2):
            sub = ids[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1]
            if (sub >= 0).any():
                return sub[sub >= 0][0]
        return -1

    def _barrels(self, grid, layers, node_id):
        """Resistor links (node_a, node_b, conductance, barrel index) and the
        list of barrels."""
        lay = self.layout
        z = lay.layer_z()
        links, barrels = [], []
        holes = [(v.x, v.y, v.drill, lay.layers_between(*v.layers), "via", "") for v in lay.vias
                 if v.net == self.net]
        holes += [(p.x, p.y, p.drill, p.layers, "pad", p.name) for p in lay.pads
                  if p.net == self.net and p.drill > 0 and len(p.layers) > 1]
        for x, y, drill, span, kind, name in holes:
            present = [(l, self._node_near(node_id[l], grid, x, y)) for l in span if l in node_id]
            present = [(l, n) for l, n in present if n >= 0]
            if len(present) < 2:
                continue
            area = np.pi * max(drill - self.plating, self.plating) * self.plating
            idx = len(barrels)
            barrels.append((x, y, drill, kind, name))
            for (la, na), (lb, nb) in zip(present[:-1], present[1:]):
                links.append((na, nb, self.sigma * area / abs(z[lb] - z[la]), idx))
        return links, barrels

    # ---------------------------------------------------------------- solve
    def solve(self, sigma_scale=None):
        """Solve the net.  ``sigma_scale`` maps layer name -> (nx, ny) array
        multiplying the copper conductivity (temperature feedback)."""
        if not self.sources:
            raise ValueError("at least one source is needed")
        lay = self.layout
        grid, layers, node_id, fills, meshes, tri_cells, n_cu = self._build()
        warnings = []

        rows, cols, vals = [], [], []
        g_tri = {}
        K = None
        blocks = []
        for name, mesh, off in meshes:
            ci, cj = tri_cells[name][:, 0], tri_cells[name][:, 1]
            g = self.sigma * lay.layer(name).thickness * fills[name][ci, cj]
            if sigma_scale is not None and name in sigma_scale:
                g = g * sigma_scale[name][ci, cj]
            g_tri[name] = g
            blocks.append(fem.stiffness(mesh, g))
        K = sp.block_diag(blocks, format="csr")

        links, barrels = self._barrels(grid, layers, node_id)
        n_src = len(self.sources)
        n = n_cu + n_src
        for a, b, g, _ in links:
            rows += [a, b, a, b]
            cols += [a, b, b, a]
            vals += [g, g, -g, -g]

        fixed, values = [], []
        src_pad_nodes = {}
        for k, (name, (pads, volt, r_ser)) in enumerate(self.sources.items()):
            nodes = np.unique(np.concatenate([self._pad_nodes(p, grid, node_id) for p in pads]))
            if len(nodes) == 0:
                raise ValueError(f"source {name!r}: pads have no copper of net {self.net!r}")
            src_pad_nodes[name] = nodes
            term = n_cu + k                       # terminal node behind the series resistance
            fixed.append(np.array([term]))
            values.append(np.array([volt]))
            if r_ser <= 0:                        # ideal source: hold the pad copper itself
                fixed.append(nodes)
                values.append(np.full(len(nodes), volt))
                continue
            g = (1.0 / r_ser) / len(nodes)
            for nd in nodes:
                rows += [nd, term, nd, term]
                cols += [nd, term, term, nd]
                vals += [g, g, -g, -g]
        fixed = np.concatenate(fixed)
        values = np.concatenate(values)
        if len(np.unique(fixed)) != len(fixed):
            raise ValueError("two sources share a pad")

        rhs = np.zeros(n)
        sink_pads = {}
        for name, (pads, cur) in self.sinks.items():
            per = []
            for p in pads:
                nodes = self._pad_nodes(p, grid, node_id)
                if len(nodes) == 0:
                    raise ValueError(f"sink {name!r}: pad {p.name} has no copper of net {self.net!r}")
                per.append((p, nodes))
            sink_pads[name] = per

        A = sp.bmat([[K, None], [None, sp.csr_matrix((n_src, n_src))]], format="csr")
        A = A + sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()

        # copper not connected to any source would make the system singular
        _, label = connected_components(A, directed=False)
        live = np.zeros(label.max() + 1, dtype=bool)
        live[label[fixed]] = True
        dead = np.flatnonzero(~live[label])
        sink_nodes, open_sinks = {}, []
        for name, per in sink_pads.items():
            good = [(p, nodes) for p, nodes in per if live[label[nodes]].all()]
            if not good:                      # no copper path at all: report it, carry no current
                open_sinks.append(name)
                warnings.append(f"load {name} is not connected to a source through the copper of "
                                f"{self.net!r} (unrouted, or thinner than the grid can follow)")
                continue
            if len(good) < len(per):
                missing = ", ".join(p.name for p, nodes in per if not live[label[nodes]].all())
                warnings.append(f"load {name}: pad {missing} is not connected to a source; its share of "
                                "the current goes through the other pads")
            cur = self.sinks[name][1]
            for p, nodes in good:
                rhs[nodes] -= cur / len(good) / len(nodes)
            sink_nodes[name] = np.unique(np.concatenate([nodes for p, nodes in good]))
        if len(dead):
            islands = len(np.unique(label[dead]))
            warnings.append(f"{islands} copper island(s) of the net are not connected to a source")
        dead = np.setdiff1d(dead, fixed)
        fix_all = np.concatenate([fixed, dead]).astype(np.int64)
        val_all = np.concatenate([values, np.zeros(len(dead))])
        v = fem.solve(A, rhs, fix_all, val_all)
        v_plot = v.copy()
        v_plot[dead] = np.nan

        reaction = A @ v - rhs
        res_v, res_j, res_p = {}, {}, {}
        power = 0.0
        for name, mesh, off in meshes:
            vl = v[off:off + mesh.n_nodes]
            grad = mesh.gradient(vl)
            e2 = np.sum(grad * grad, axis=1)
            power += float(np.sum(g_tri[name] * e2 * mesh.area))
            ids = node_id[name]
            vv = np.full(ids.shape, np.nan)
            vv[ids >= 0] = v_plot[ids[ids >= 0]]
            res_v[name] = vv
            half = mesh.n_tris // 2
            ci, cj = tri_cells[name][:half, 0], tri_cells[name][:half, 1]
            jm = np.full((grid.nx, grid.ny), np.nan)
            pm = np.zeros((grid.nx, grid.ny))
            scale = 1.0 if sigma_scale is None or name not in sigma_scale else sigma_scale[name][ci, cj]
            jm[ci, cj] = self.sigma * scale * 0.5 * (np.sqrt(e2[:half]) + np.sqrt(e2[half:]))
            pm[ci, cj] = 0.5 * (g_tri[name][:half] * e2[:half] + g_tri[name][half:] * e2[half:])
            res_j[name], res_p[name] = jm, pm

        via_cur = np.zeros(len(barrels))
        p_vias = 0.0
        for a, b, g, idx in links:
            i = g * (v[a] - v[b])
            via_cur[idx] = max(via_cur[idx], abs(i))
            p_vias += i * (v[a] - v[b])
        vias = [ViaCurrent(x, y, float(c), d, kind, nm)
                for (x, y, d, kind, nm), c in zip(barrels, via_cur)]
        vias.sort(key=lambda q: -q.current)

        src_i = {nm: float(reaction[n_cu + k] + (reaction[src_pad_nodes[nm]].sum()
                                                 if self.sources[nm][2] <= 0 else 0.0))
                 for k, nm in enumerate(self.sources)}
        src_v = {nm: float(v[src_pad_nodes[nm]].mean()) for nm in self.sources}
        sink_v = {nm: (float(v[nd].mean()), float(v[nd].min())) for nm, nd in sink_nodes.items()}
        return DCNetResult(net=self.net, grid=grid, layers=layers, voltage=res_v,
                           current_density=res_j, power_density=res_p, source_current=src_i,
                           source_voltage=src_v, sink_voltage=sink_v,
                           sink_current={k: c for k, (_, c) in self.sinks.items() if k in sink_nodes},
                           vias=vias, power=power + p_vias, power_vias=p_vias, warnings=warnings,
                           open_sinks=open_sinks)
