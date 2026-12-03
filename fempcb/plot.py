"""Matplotlib helpers (matplotlib is only imported when these are called)."""
from __future__ import annotations

import numpy as np


def plot_nodal(mesh, u, ax=None, scale=1e3, cmap="viridis", label=None, levels=0, **kw):
    """Smooth colour map of a nodal field.  Axes are in mm by default."""
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation

    ax = ax or plt.gca()
    tri = Triangulation(mesh.nodes[:, 0] * scale, mesh.nodes[:, 1] * scale, mesh.tris)
    im = ax.tripcolor(tri, u, shading="gouraud", cmap=cmap, **kw)
    if levels:
        ax.tricontour(tri, u, levels=levels, colors="k", linewidths=0.4, alpha=0.6)
    ax.set_aspect("equal")
    plt.colorbar(im, ax=ax, label=label, shrink=0.8)
    return im


def plot_tri(mesh, q, ax=None, scale=1e3, cmap="magma", label=None, **kw):
    """Colour map of a per-triangle quantity."""
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation

    ax = ax or plt.gca()
    tri = Triangulation(mesh.nodes[:, 0] * scale, mesh.nodes[:, 1] * scale, mesh.tris)
    im = ax.tripcolor(tri, facecolors=q, cmap=cmap, **kw)
    ax.set_aspect("equal")
    plt.colorbar(im, ax=ax, label=label, shrink=0.8)
    return im


def plot_xsection(tline, drive=None, ax=None, window=None, levels=14):
    """Potential map of a solved cross-section.

    ``drive`` is the voltage on each signal conductor (default: 1 V on the
    first; use ``[1, -1]`` for the odd mode of a pair).  ``window`` =
    (x0, x1, y0, y1) in metres zooms the view.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ax = ax or plt.gca()
    drive = np.zeros(tline.n) if drive is None else np.asarray(drive, dtype=float)
    if not drive.any():
        drive[0] = 1.0
    u = tline.potential @ drive
    vmax = np.abs(drive).max()
    cmap = "RdBu_r" if drive.min() < 0 else "viridis"
    plot_nodal(tline.mesh, u, ax=ax, cmap=cmap, label="potential (V)", levels=levels,
               vmin=-vmax if drive.min() < 0 else 0.0, vmax=vmax)
    xs = tline.xsection
    for d in xs.dielectrics:
        ax.add_patch(Rectangle((d.x0 * 1e3, d.y0 * 1e3), (d.x1 - d.x0) * 1e3, (d.y1 - d.y0) * 1e3,
                               fill=False, ec="w", lw=0.6, ls="--"))
    for c in xs.conductors:
        hgt = max(c.y1 - c.y0, 0.004 * xs.height)
        ax.add_patch(Rectangle((c.x0 * 1e3, c.y0 * 1e3), (c.x1 - c.x0) * 1e3, hgt * 1e3,
                               fc="#c87533", ec="k", lw=0.5))
    if window:
        ax.set_xlim(window[0] * 1e3, window[1] * 1e3)
        ax.set_ylim(window[2] * 1e3, window[3] * 1e3)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    return ax
