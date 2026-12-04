"""Rasterise layout copper onto a uniform grid.

The analyses work on a pixel grid: each copper layer becomes an array with
the copper fill fraction of every cell.  Features narrower than a cell are
drawn one cell wide with a proportionally reduced fill, so thin tracks stay
connected and keep their true conductance per length.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geom import rotate


@dataclass
class Grid:
    x0: float
    y0: float
    pitch: float
    nx: int
    ny: int

    @classmethod
    def for_layout(cls, layout, pitch, margin=0.0):
        bx0, by0, bx1, by1 = layout.bbox
        bx0, by0, bx1, by1 = bx0 - margin, by0 - margin, bx1 + margin, by1 + margin
        nx = max(1, int(np.ceil((bx1 - bx0) / pitch - 1e-9)))
        ny = max(1, int(np.ceil((by1 - by0) / pitch - 1e-9)))
        return cls(bx0, by0, pitch, nx, ny)

    @property
    def xc(self):
        return self.x0 + (np.arange(self.nx) + 0.5) * self.pitch

    @property
    def yc(self):
        return self.y0 + (np.arange(self.ny) + 0.5) * self.pitch

    @property
    def xn(self):
        return self.x0 + np.arange(self.nx + 1) * self.pitch

    @property
    def yn(self):
        return self.y0 + np.arange(self.ny + 1) * self.pitch

    @property
    def extent(self):
        return (self.x0, self.x0 + self.nx * self.pitch, self.y0, self.y0 + self.ny * self.pitch)

    def cell(self, x, y):
        """Index of the cell containing a point, clipped to the grid."""
        i = int(np.clip((x - self.x0) // self.pitch, 0, self.nx - 1))
        j = int(np.clip((y - self.y0) // self.pitch, 0, self.ny - 1))
        return i, j

    def _window(self, xa, ya, xb, yb):
        i0 = max(0, int(np.floor((xa - self.x0) / self.pitch)))
        i1 = min(self.nx, int(np.ceil((xb - self.x0) / self.pitch)))
        j0 = max(0, int(np.floor((ya - self.y0) / self.pitch)))
        j1 = min(self.ny, int(np.ceil((yb - self.y0) / self.pitch)))
        return i0, i1, j0, j1

    # ------------------------------------------------------------ primitives
    def polygon_mask(self, pts):
        """Even-odd fill of a polygon; returns (i0, j0, mask) or None."""
        pts = np.asarray(pts, dtype=float)
        i0, i1, j0, j1 = self._window(pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
        if i1 <= i0 or j1 <= j0:
            return None
        xa, ya = pts[:, 0], pts[:, 1]
        xb, yb = np.roll(xa, -1), np.roll(ya, -1)
        ok = ya != yb
        xa, ya, xb, yb = xa[ok], ya[ok], xb[ok], yb[ok]
        ncol = i1 - i0
        yc = self.yc[j0:j1]
        x_first = self.x0 + (i0 + 0.5) * self.pitch
        toggles = np.zeros((j1 - j0, ncol + 1), dtype=np.int32)
        step = max(1, int(4_000_000 // max(len(xa), 1)))
        for r0 in range(0, len(yc), step):
            y = yc[r0:r0 + step, None]
            cross = (ya[None, :] <= y) != (yb[None, :] <= y)
            rr, ee = np.nonzero(cross)
            xs = xa[ee] + (y[rr, 0] - ya[ee]) * (xb[ee] - xa[ee]) / (yb[ee] - ya[ee])
            col = np.clip(np.ceil((xs - x_first) / self.pitch), 0, ncol).astype(np.int64)
            np.add.at(toggles, (rr + r0, col), 1)
        mask = (np.cumsum(toggles, axis=1)[:, :ncol] % 2).astype(bool).T
        return i0, j0, mask

    def _paint(self, fill, i0, j0, mask, value=1.0):
        sub = fill[i0:i0 + mask.shape[0], j0:j0 + mask.shape[1]]
        np.maximum(sub, np.where(mask, value, 0.0), out=sub)

    def polygon_cover(self, pts, ss=None):
        """Fraction of each cell covered by a polygon, by sampling ``ss`` x
        ``ss`` points per cell; returns (i0, j0, cover) or None."""
        pts = np.asarray(pts, dtype=float)
        if ss is None:                       # fewer samples for shapes that span a huge window
            span = (np.ptp(pts[:, 0]) / self.pitch + 2) * (np.ptp(pts[:, 1]) / self.pitch + 2)
            ss = 3 if span < 1.5e6 else 2
        fine = Grid(self.x0, self.y0, self.pitch / ss, self.nx * ss, self.ny * ss)
        res = fine.polygon_mask(pts)
        if res is None:
            return None
        a0, b0, m = res
        i0, j0 = a0 // ss, b0 // ss
        i1, j1 = -(-(a0 + m.shape[0]) // ss), -(-(b0 + m.shape[1]) // ss)
        big = np.zeros(((i1 - i0) * ss, (j1 - j0) * ss), dtype=np.float32)
        big[a0 - i0 * ss:a0 - i0 * ss + m.shape[0], b0 - j0 * ss:b0 - j0 * ss + m.shape[1]] = m
        cover = big.reshape(i1 - i0, ss, j1 - j0, ss).mean(axis=(1, 3))
        return i0, j0, cover

    def paint_polygon(self, fill, pts, value=1.0, holes=()):
        """Paint a polygon (minus its holes) by area coverage, so the
        conductance of a narrow shape does not depend on the grid."""
        res = self.polygon_cover(pts)
        if res is None:
            return
        i0, j0, cover = res
        for h in holes:
            cut = self.polygon_cover(h)
            if cut is None:
                continue
            a0, b0, cm = cut
            # overlap of the hole window with the outline window
            ia, ib = max(i0, a0), min(i0 + cover.shape[0], a0 + cm.shape[0])
            ja, jb = max(j0, b0), min(j0 + cover.shape[1], b0 + cm.shape[1])
            if ib > ia and jb > ja:
                view = cover[ia - i0:ib - i0, ja - j0:jb - j0]
                np.clip(view - cm[ia - a0:ib - a0, ja - b0:jb - b0], 0.0, 1.0, out=view)
        sub = fill[i0:i0 + cover.shape[0], j0:j0 + cover.shape[1]]
        np.maximum(sub, value * cover[:sub.shape[0], :sub.shape[1]], out=sub)

    def paint_segment(self, fill, xa, ya, xb, yb, width):
        """Stadium (thick line), painted by area coverage.

        A cell gets the fraction of it that the track covers, estimated from
        the distance of its centre to the track axis with a ramp one cell
        wide.  Summed across the track the coverage equals width / pitch for
        any position of the track on the grid, so the conductance of a track
        does not depend on how it falls on the raster.  Tracks narrower than
        a cell keep that property through a reduced peak value.
        """
        r = 0.5 * width
        p = self.pitch
        reach = r + 0.5 * p
        i0, i1, j0, j1 = self._window(min(xa, xb) - reach, min(ya, yb) - reach,
                                      max(xa, xb) + reach, max(ya, yb) + reach)
        if i1 <= i0 or j1 <= j0:
            return
        X = self.xc[i0:i1, None]
        Y = self.yc[None, j0:j1]
        dx, dy = xb - xa, yb - ya
        l2 = dx * dx + dy * dy
        t = np.clip(((X - xa) * dx + (Y - ya) * dy) / l2, 0.0, 1.0) if l2 > 0 else 0.0
        d = np.sqrt((X - xa - t * dx) ** 2 + (Y - ya - t * dy) ** 2)
        cover = np.clip(0.5 + (r - d) / p, 0.0, 1.0)
        if r < 0.5 * p:                      # ramp area (p/2 + r)^2 / p must equal the width 2 r
            cover *= 2.0 * r * p / (0.5 * p + r) ** 2
        view = fill[i0:i1, j0:j1]
        np.maximum(view, cover, out=view)

    def paint_circle(self, fill, x, y, diameter):
        self.paint_segment(fill, x, y, x, y, diameter)

    def paint_rect(self, fill, x, y, w, h, rot=0.0):
        hw, hh = max(0.5 * w, 0.5 * self.pitch), max(0.5 * h, 0.5 * self.pitch)
        cx, cy = rotate(np.array([-hw, hw, hw, -hw]), np.array([-hh, -hh, hh, hh]), rot)
        i0, i1, j0, j1 = self._window(x + cx.min(), y + cy.min(), x + cx.max(), y + cy.max())
        if i1 <= i0 or j1 <= j0:
            return
        X = self.xc[i0:i1, None] - x
        Y = self.yc[None, j0:j1] - y
        u, v = rotate(X, Y, -rot)
        self._paint(fill, i0, j0, (np.abs(u) <= hw) & (np.abs(v) <= hh))

    def paint_pad(self, fill, pad):
        if pad.shape == "polygon" and pad.points is not None:
            self.paint_polygon(fill, pad.points)
            self.paint_circle(fill, pad.x, pad.y, min(pad.w, pad.h))
        elif pad.shape == "circle":
            self.paint_circle(fill, pad.x, pad.y, pad.w)
        elif pad.shape == "oval":
            d = min(pad.w, pad.h)
            half = 0.5 * (max(pad.w, pad.h) - d)
            ex, ey = rotate(half if pad.w >= pad.h else 0.0, 0.0 if pad.w >= pad.h else half, pad.rot)
            self.paint_segment(fill, pad.x - ex, pad.y - ey, pad.x + ex, pad.y + ey, d)
        else:
            self.paint_rect(fill, pad.x, pad.y, pad.w, pad.h, pad.rot)


def _net_filter(net):
    if net is None:
        return lambda n: True
    if isinstance(net, str):
        return lambda n: n == net
    wanted = set(net)
    return lambda n: n in wanted


def raster_layer(layout, layer, grid, net=None):
    """Copper fill fraction (nx, ny) of one layer, for one net, a set of
    nets, or all copper (``net=None``)."""
    keep = _net_filter(net)
    fill = np.zeros((grid.nx, grid.ny))
    for p in layout.polygons:
        if p.layer == layer and keep(p.net):
            grid.paint_polygon(fill, p.points, holes=p.holes)
    for t in layout.tracks:
        if t.layer == layer and keep(t.net):
            grid.paint_segment(fill, t.x0, t.y0, t.x1, t.y1, t.width)
    for p in layout.pads:
        if layer in p.layers and keep(p.net):
            grid.paint_pad(fill, p)
    order = layout.copper_layers
    k = order.index(layer)
    for v in layout.vias:
        if keep(v.net) and order.index(v.layers[0]) <= k <= order.index(v.layers[1]):
            grid.paint_circle(fill, v.x, v.y, v.size)
    return fill


def raster_outline(layout, grid):
    """Boolean (nx, ny) mask of the board area (outline minus cut-outs)."""
    if not layout.outline:
        return np.ones((grid.nx, grid.ny), dtype=bool)
    mask = np.zeros((grid.nx, grid.ny), dtype=bool)
    for k, loop in enumerate(layout.outline):
        res = grid.polygon_mask(loop)
        if res is None:
            continue
        i0, j0, m = res
        sub = mask[i0:i0 + m.shape[0], j0:j0 + m.shape[1]]
        if k == 0:
            sub |= m
        else:
            sub &= ~m      # inner loops are cut-outs
    return mask
