"""Board outlines / copper shapes in the layout (x-y) plane."""
from __future__ import annotations

import numpy as np

from .mesh import graded_axis, merge_breaks, tensor_mesh


class Board:
    """A 2-D copper shape or board outline built from rectangles.

    The shape is the union of the added rectangles minus the cut rectangles
    and circles (via anti-pads, slots, plane splits).  Circles are resolved on
    the mesh grid, so use a mesh size a few times smaller than their radius.
    """

    def __init__(self):
        self._add = []
        self._cut = []
        self._circles = []
        self._marks = []
        self._cache = {}

    def add_rect(self, x0, y0, x1, y1):
        self._add.append(_norm(x0, y0, x1, y1))
        self._cache.clear()
        return self

    def cut_rect(self, x0, y0, x1, y1):
        self._cut.append(_norm(x0, y0, x1, y1))
        self._cache.clear()
        return self

    def cut_circle(self, cx, cy, r):
        self._circles.append((cx, cy, r))
        self._cache.clear()
        return self

    def mark(self, rect):
        """Make the mesh conform to a rectangle (pad, component footprint)."""
        r = _norm(*rect)
        if r not in self._marks:
            self._marks.append(r)
            self._cache.clear()
        return r

    @property
    def bbox(self):
        a = np.array(self._add)
        return a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max()

    def mesh(self, h):
        """Triangle mesh of the shape with target element size ``h``."""
        if not self._add:
            raise ValueError("board has no area: call add_rect first")
        if h in self._cache:
            return self._cache[h]
        bx0, by0, bx1, by1 = self.bbox
        tol = 1e-9 * max(bx1 - bx0, by1 - by0)
        xb, yb = [], []
        for r in self._add + self._cut + self._marks:
            xb += [r[0], r[2]]
            yb += [r[1], r[3]]
        for cx, cy, rad in self._circles:
            xb += [cx - rad, cx, cx + rad]
            yb += [cy - rad, cy, cy + rad]
        xb = [(min(max(v, bx0), bx1), h) for v in xb]
        yb = [(min(max(v, by0), by1), h) for v in yb]
        x = graded_axis(merge_breaks(xb, tol), h, 1.0)
        y = graded_axis(merge_breaks(yb, tol), h, 1.0)
        cx = 0.5 * (x[:-1] + x[1:])[:, None]
        cy = 0.5 * (y[:-1] + y[1:])[None, :]
        active = np.zeros((len(x) - 1, len(y) - 1), dtype=bool)
        for r in self._add:
            active |= (cx > r[0]) & (cx < r[2]) & (cy > r[1]) & (cy < r[3])
        for r in self._cut:
            active &= ~((cx > r[0]) & (cx < r[2]) & (cy > r[1]) & (cy < r[3]))
        for ox, oy, rad in self._circles:
            active &= (cx - ox) ** 2 + (cy - oy) ** 2 > rad**2
        mesh, _ = tensor_mesh(x, y, active)
        self._cache[h] = mesh
        return mesh


def _norm(x0, y0, x1, y1):
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def nodes_in(mesh, rect, tol):
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    return np.flatnonzero((x >= rect[0] - tol) & (x <= rect[2] + tol)
                          & (y >= rect[1] - tol) & (y <= rect[3] + tol))


def tris_in(mesh, rect):
    x, y = mesh.centroid[:, 0], mesh.centroid[:, 1]
    return np.flatnonzero((x > rect[0]) & (x < rect[2]) & (y > rect[1]) & (y < rect[3]))
