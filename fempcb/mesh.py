"""Triangular meshes on graded tensor grids.

PCB geometry is overwhelmingly rectilinear (traces, planes, dielectric
layers), so the mesher builds a tensor-product grid whose lines snap to every
geometry edge, grades the spacing towards the edges that carry field
singularities, and splits each cell into two triangles.  No external mesher
is needed.
"""
from __future__ import annotations

import numpy as np


def merge_breaks(pairs, tol):
    """Merge (coordinate, local_h) pairs closer than ``tol``; keep smallest h."""
    out = []
    for x, h in sorted(pairs):
        if out and abs(x - out[-1][0]) <= tol:
            out[-1] = (out[-1][0], min(out[-1][1], h))
        else:
            out.append((float(x), float(h)))
    return out


def graded_axis(pairs, h_max, growth=1.25):
    """1-D point distribution through a set of mandatory break points.

    ``pairs`` is a list of ``(coordinate, local_h)``.  The target spacing at
    position x is ``min(h_max, min_i(h_i + (growth-1)*|x - x_i|))``, i.e. the
    spacing equals ``h_i`` at break i and grows geometrically away from it.
    """
    pairs = sorted(pairs)
    xs = np.array([p[0] for p in pairs])
    hs = np.array([p[1] for p in pairs])
    g = growth - 1.0

    def size(x):
        return float(min(h_max, np.min(hs + g * np.abs(xs - x))))

    coords = [xs[0]]
    for a, b in zip(xs[:-1], xs[1:]):
        length = b - a
        steps = []
        x = a
        while x < b:
            s = size(x)
            s = size(min(b, x + 0.5 * s))
            steps.append(s)
            x += s
        steps = np.array(steps)
        if len(steps) > 1 and steps.sum() - length > 0.5 * steps[-1]:
            steps = steps[:-1]
        steps *= length / steps.sum()
        pts = a + np.cumsum(steps)
        pts[-1] = b
        coords.extend(pts.tolist())
    return np.array(coords)


class TriMesh:
    """Linear (P1) triangle mesh."""

    def __init__(self, nodes, tris):
        self.nodes = np.asarray(nodes, dtype=float)
        self.tris = np.asarray(tris, dtype=np.int64)
        p = self.nodes[self.tris]
        x, y = p[:, :, 0], p[:, :, 1]
        # shape-function gradient coefficients: grad N_i = (b_i, c_i) / (2A)
        self._b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1)
        self._c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1)
        area2 = np.sum(x * self._b, axis=1)
        if np.any(area2 <= 0):
            raise ValueError("mesh has degenerate or clockwise triangles")
        self.area = 0.5 * area2
        self.centroid = p.mean(axis=1)

    @property
    def n_nodes(self):
        return len(self.nodes)

    @property
    def n_tris(self):
        return len(self.tris)

    def grad_coeffs(self):
        """Return (gx, gy), each (n_tris, 3): gradients of the 3 shape functions."""
        a2 = (2.0 * self.area)[:, None]
        return self._b / a2, self._c / a2

    def gradient(self, u):
        """Element-wise gradient of a nodal field (or fields, shape (n, m))."""
        gx, gy = self.grad_coeffs()
        ue = np.asarray(u)[self.tris]  # (nt, 3) or (nt, 3, m)
        if ue.ndim == 2:
            return np.stack([np.sum(gx * ue, 1), np.sum(gy * ue, 1)], axis=1)
        return np.stack([np.einsum("ti,tim->tm", gx, ue), np.einsum("ti,tim->tm", gy, ue)], axis=1)

    def tri_mean(self, u):
        return np.asarray(u)[self.tris].mean(axis=1)


def tensor_mesh(x, y, active=None):
    """Triangulate the tensor grid x (*) y.

    Each cell is split into two triangles with an alternating ("union jack")
    diagonal so the mesh has no directional bias.  ``active`` is an optional
    boolean array of shape (len(x)-1, len(y)-1); inactive cells are dropped and
    unused nodes removed.

    Returns ``(mesh, tri_cell)`` where ``tri_cell[t] = (i, j)`` is the grid
    cell of triangle t.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    X, Y = np.meshgrid(x, y, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    if active is not None:
        keep = np.asarray(active, dtype=bool).ravel()
        i, j = i[keep], j[keep]
    n00 = i * ny + j
    n10 = (i + 1) * ny + j
    n01 = i * ny + j + 1
    n11 = (i + 1) * ny + j + 1
    even = (((i + j) % 2) == 0)[:, None]
    t1 = np.where(even, np.column_stack([n00, n10, n11]), np.column_stack([n00, n10, n01]))
    t2 = np.where(even, np.column_stack([n00, n11, n01]), np.column_stack([n10, n11, n01]))
    tris = np.vstack([t1, t2])
    tri_cell = np.vstack([np.column_stack([i, j])] * 2)
    if active is not None:
        used = np.unique(tris)
        remap = -np.ones(len(nodes), dtype=np.int64)
        remap[used] = np.arange(len(used))
        nodes = nodes[used]
        tris = remap[tris]
    return TriMesh(nodes, tris), tri_cell


def submesh(mesh, keep):
    """Mesh made of the triangles selected by the boolean mask ``keep``.

    Returns ``(mesh, node_index)`` where ``node_index`` gives, for each node
    of the new mesh, its index in the original one.
    """
    tris = mesh.tris[np.asarray(keep, dtype=bool)]
    used = np.unique(tris)
    remap = -np.ones(mesh.n_nodes, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return TriMesh(mesh.nodes[used], remap[tris]), used
