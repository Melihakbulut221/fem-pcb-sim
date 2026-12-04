"""Figures for layout-based results (PNG bytes, matplotlib Agg backend)."""
from __future__ import annotations

import io

import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _png(fig, dpi=110):
    plt = _plt()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _decorate(ax, layout, refs=(), side=None, color="w"):
    for k, loop in enumerate(layout.outline):
        p = np.vstack([loop, loop[:1]]) * 1e3
        ax.plot(p[:, 0], p[:, 1], color="0.35", lw=0.8)
    for ref in refs:
        c = layout.components.get(ref)
        if c is None or c.bbox is None or (side and c.side != side):
            continue
        x0, y0, x1, y1 = (v * 1e3 for v in c.bbox)
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=color, lw=0.9)
        ax.annotate(ref, (0.5 * (x0 + x1), y1), color=color, fontsize=7, ha="center", va="bottom")
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    if getattr(layout, "y_down", False):                     # numbers as the layout editor shows them
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{-v + 0.0:g}"))


def _grid_axes(n, width=6.2, height=4.6, cols=2):
    plt = _plt()
    cols = min(cols, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, height * rows), squeeze=False)
    flat = list(axes.ravel())
    for ax in flat[n:]:
        ax.axis("off")
    return fig, flat[:n]


def fig_layers(layout, pitch=None, max_layers=8):
    """Copper of each layer."""
    from .layout.raster import Grid, raster_layer
    from .pdn import auto_pitch
    grid = Grid.for_layout(layout, pitch or auto_pitch(layout, 250_000))
    layers = layout.copper_layers[:max_layers]
    fig, axes = _grid_axes(len(layers), cols=2 if len(layers) < 5 else 4, width=5.0, height=3.8)
    ext = np.array(grid.extent) * 1e3
    for ax, name in zip(axes, layers):
        f = raster_layer(layout, name, grid)
        ax.imshow(f.T, origin="lower", extent=ext, cmap="copper", vmin=0, vmax=1.15, interpolation="nearest")
        ax.set_title(f"{name}  ({100 * f.mean():.0f} % copper)", fontsize=10)
        _decorate(ax, layout)
    return _png(fig)


def fig_findings(layout, checks, pitch=None):
    """The board with a numbered mark at every failed check that has a
    place.  Returns ``(png, [(number, check), ...])``; ``(None, [])`` when
    nothing is to be shown."""
    from .layout.raster import Grid, raster_layer
    from .pdn import auto_pitch
    marks = [c for c in checks if c.status == "fail" and getattr(c, "at", None) is not None]
    if not marks:
        return None, []
    plt = _plt()
    grid = Grid.for_layout(layout, pitch or auto_pitch(layout, 250_000))
    cover = sum(raster_layer(layout, name, grid) for name in layout.copper_layers) / len(layout.copper_layers)
    x0, y0, x1, y1 = (v * 1e3 for v in layout.bbox)
    w = 9.5
    fig, ax = plt.subplots(figsize=(w, max(3.0, min(9.0, w * (y1 - y0) / max(x1 - x0, 1e-9))) + 0.6))
    ax.imshow(cover.T, origin="lower", extent=np.array(grid.extent) * 1e3, cmap="Greys", vmin=0, vmax=2.2,
              interpolation="nearest")
    _decorate(ax, layout)
    for c in layout.components.values():
        if c.bbox is not None:
            bx0, by0, bx1, by1 = (v * 1e3 for v in c.bbox)
            ax.plot([bx0, bx1, bx1, bx0, bx0], [by0, by0, by1, by1, by0], color="0.55", lw=0.5)
    numbered, spots = [], []
    near = 0.022 * float(np.hypot(x1 - x0, y1 - y0))          # marks closer than this would overlap
    for c in marks:
        x, y = c.at[0] * 1e3, c.at[1] * 1e3
        k = next((i for i, (sx, sy) in enumerate(spots) if np.hypot(x - sx, y - sy) < near), None)
        if k is None:
            spots.append((x, y))
            k = len(spots) - 1
            ax.plot(x, y, "o", ms=17, mfc="#d62828", mec="w", mew=1.4, alpha=0.92, zorder=5)
            ax.annotate(str(k + 1), (x, y), color="w", fontsize=9, fontweight="bold", ha="center",
                        va="center", zorder=6)
        numbered.append((k + 1, c))
    ax.set_title("Where the failed checks are", fontsize=11)
    return _png(fig), numbered


def _busy_layers(result, limit=4):
    power = {l: float(np.nansum(result.power_density[l])) for l in result.layers}
    return sorted(result.layers, key=lambda l: -power[l])[:limit]


def fig_dc(result, layout, refs=()):
    """Voltage drop (top row) and current density (bottom row) of the layers
    that carry most of the current."""
    plt = _plt()
    layers = _busy_layers(result)
    layers = [l for l in result.layers if l in layers]
    fig, axes = plt.subplots(2, len(layers), figsize=(5.6 * len(layers), 8.2), squeeze=False)
    ext = np.array(result.grid.extent) * 1e3
    vmax = max(float(np.nanmax(result.v_max - result.voltage[l])) for l in layers) * 1e3
    jmax = result.j_max * 1e-6
    # the scale ends where 99.5 % of the copper lies below: one crowded corner does not blacken the rest
    js = np.concatenate([result.j_smooth(l)[~np.isnan(result.j_smooth(l))].ravel() for l in layers] or [np.zeros(1)])
    jtop = min(jmax, max(float(np.percentile(js, 99.5)) * 1e-6, 0.25 * jmax)) if len(js) else jmax
    for k, name in enumerate(layers):
        ax = axes[0, k]
        im = ax.imshow((result.v_max - result.voltage[name]).T * 1e3, origin="lower", extent=ext,
                       cmap="viridis", vmin=0, vmax=vmax or 1e-9)
        plt.colorbar(im, ax=ax, label="drop (mV)", shrink=0.75)
        ax.set_title(f"{result.net} on {name}: voltage drop", fontsize=10)
        _decorate(ax, layout, refs)
        ax = axes[1, k]
        im = ax.imshow(result.j_smooth(name).T * 1e-6, origin="lower", extent=ext, cmap="turbo",
                       vmin=0, vmax=jtop or 1e-9)
        plt.colorbar(im, ax=ax, label="current density (A/mm2)", shrink=0.75,
                     extend="max" if jtop < jmax else "neither")
        hot = [v for v in result.vias[:15] if v.current > 0.5 * result.via_max]
        if hot:
            ax.scatter([v.x * 1e3 for v in hot], [v.y * 1e3 for v in hot], s=14, facecolors="none",
                       edgecolors="cyan", linewidths=0.7, label="busiest vias")
            ax.legend(fontsize=7, loc="upper right")
        ax.set_title(f"{name}: current density (peak {jmax:.3g} A/mm2)", fontsize=10)
        _decorate(ax, layout, refs)
    fig.tight_layout()
    return _png(fig)


def fig_thermal(result, layout):
    """Temperature of the top and bottom layers with the powered parts."""
    plt = _plt()
    layers = [result.layers[0]] + ([result.layers[-1]] if len(result.layers) > 1 else [])
    fig, axes = plt.subplots(1, len(layers), figsize=(6.6 * len(layers), 5.0), squeeze=False)
    ext = np.array(result.grid.extent) * 1e3
    refs = [c.ref for c in result.components]
    for ax, name, side in zip(axes[0], layers, ("top", "bottom")):
        im = ax.imshow(result.temperature[name].T, origin="lower", extent=ext, cmap="inferno",
                       vmin=result.t_min, vmax=result.t_max)
        plt.colorbar(im, ax=ax, label="T (C)", shrink=0.75)
        ax.set_title(f"{name}: {np.nanmin(result.temperature[name]):.1f} .. "
                     f"{np.nanmax(result.temperature[name]):.1f} C", fontsize=10)
        _decorate(ax, layout, refs, side=side, color="c")
    fig.tight_layout()
    return _png(fig)


def fig_zscan(result, layout, target=None):
    """Tracks coloured by characteristic impedance; unreferenced in red dash."""
    plt = _plt()
    from matplotlib.collections import LineCollection
    layers = [l for l in layout.copper_layers if any(s.layer == l for s in result.segments)]
    fig, axes = _grid_axes(max(len(layers), 1), cols=2)
    z = np.array([s.z0 for s in result.segments if s.kind != "none"])
    lo, hi = (np.percentile(z, 2), np.percentile(z, 98)) if len(z) else (40, 60)
    if target:
        lo, hi = min(lo, 0.8 * target), max(hi, 1.2 * target)
    tracks = {}
    for t in layout.tracks:
        tracks.setdefault((t.net, t.layer, round(0.5 * (t.x0 + t.x1), 7), round(0.5 * (t.y0 + t.y1), 7)), t)
    for ax, name in zip(axes, layers):
        good, col, bad = [], [], []
        for s in result.segments:
            if s.layer != name:
                continue
            t = tracks.get((s.net, s.layer, round(s.x, 7), round(s.y, 7)))
            if t is None:
                continue
            seg = [(t.x0 * 1e3, t.y0 * 1e3), (t.x1 * 1e3, t.y1 * 1e3)]
            if s.kind == "none" or s.gap:
                bad.append(seg)
            else:
                good.append(seg)
                col.append(s.z0)
        lc = LineCollection(good, array=np.array(col), cmap="turbo", linewidths=1.3)
        lc.set_clim(lo, hi)
        ax.add_collection(lc)
        if bad:
            ax.add_collection(LineCollection(bad, colors="red", linewidths=1.6, linestyles="dashed",
                                             label="no reference / plane gap"))
            ax.legend(fontsize=7, loc="upper right")
        plt.colorbar(lc, ax=ax, label="Z0 (ohm)", shrink=0.75)
        ax.set_title(f"{name}: track impedance", fontsize=10)
        _decorate(ax, layout)
        ax.autoscale()
    fig.tight_layout()
    return _png(fig)


def fig_pdn(result, target=None, f_max=None, suggested=None):
    """|Z| of the power plane seen from each port; ``suggested`` maps a port
    to a :class:`fempcb.planepair.DecapSuggestion` drawn dashed."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for name, z in result.z.items():
        line, = ax.loglog(result.freqs, np.abs(z), lw=1.6, label=f"at {name}")
        sg = (suggested or {}).get(name)
        if sg is not None and sg.z is not None:
            ax.loglog(result.freqs, np.abs(sg.z), lw=1.3, ls="--", color=line.get_color(),
                      label=f"at {name} with {sg.count} more capacitors")
    w = 2 * np.pi * result.freqs
    ax.loglog(result.freqs, 1 / (w * result.c_plane), color="0.6", lw=0.9, ls=":", label="bare plane capacitance")
    if target:
        x1 = f_max or result.freqs[-1]
        ax.plot([result.freqs[0], x1], [target, target], color="tab:red", lw=1.2, ls="--", label="target")
    lo = min(float(np.abs(z).min()) for z in result.z.values())
    hi = max(float(np.abs(z).max()) for z in result.z.values())
    ax.set_ylim(lo / 2, hi * 2)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("|Z| (ohm)")
    ax.set_title(f"{result.net}: impedance of the plane pair with {len(result.decaps)} capacitors", fontsize=10)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    return _png(fig)


def fig_tolerance(result):
    """Histogram of the impedance under manufacturing tolerances."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.hist(result.samples, bins=60, color="tab:blue", alpha=0.8)
    ax.axvline(result.nominal, color="k", lw=1.0, label="nominal")
    if result.target is not None:
        for sgn in (-1, 1):
            ax.axvline(result.target * (1 + sgn * result.tolerance_percent / 100), color="tab:red", ls="--", lw=1.1,
                       label="limits" if sgn < 0 else None)
    ax.set_xlabel("impedance (ohm)")
    ax.set_yticks([])
    ax.legend(fontsize=8)
    return _png(fig)


def fig_transient(result, limit=None):
    """Warm-up curves of a transient thermal run."""
    plt = _plt()
    h = result.history
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    t = np.array(h["time"])
    unit, div = ("s", 1.0) if t[-1] <= 600 else ("min", 60.0)
    ax.plot(t / div, h["board_max"], color="k", lw=1.8, label="hottest point of the board")
    for ref, y in sorted(h["parts"].items(), key=lambda q: -q[1][-1])[:8]:
        ax.plot(t / div, y, lw=1.2, label=f"{ref} junction")
    if limit:
        ax.axhline(limit, color="tab:red", ls="--", lw=1.0, label="board limit")
    ax.set_xlabel(f"time after switch-on ({unit})")
    ax.set_ylabel("temperature (C)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    return _png(fig)


def fig_eye(eye, title=""):
    """Eye diagram: the received PRBS7 wave folded over two bit periods."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ui = 1.0 / eye.bitrate
    ax.plot(eye.t / ui, eye.traces.T, color="tab:blue", lw=0.6, alpha=0.35)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xlabel("time (bit periods)")
    ax.set_ylabel("received / launched swing")
    ax.set_title(f"{title}  {eye.bitrate / 1e9:g} Gbit/s: height {100 * eye.height:.0f} %, "
                 f"width {eye.width:.2f} UI", fontsize=10)
    ax.grid(True, alpha=0.25)
    return _png(fig)


def fig_channel(result, il_limit=None, rl_limit=None, f_max=None):
    """Insertion and return loss of a routed net."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    f = result.freqs / 1e9
    ax.plot(f, -result.insertion_loss_db(), lw=1.8, label="S21 (insertion loss)")
    ax.plot(f, -result.return_loss_db(), lw=1.2, label="S11 (return loss)")
    x1 = (f_max or result.freqs[-1]) / 1e9
    if il_limit is not None:
        ax.plot([f[0], x1], [-il_limit, -il_limit], color="tab:red", ls="--", lw=1.0, label="insertion loss limit")
    if rl_limit is not None:
        ax.plot([f[0], x1], [-rl_limit, -rl_limit], color="tab:purple", ls=":", lw=1.0, label="return loss limit")
    ax.set_ylim(max(-60.0, float(-result.return_loss_db().max()) - 5.0), 1.0)
    ax.set_xlabel("frequency (GHz)")
    ax.set_ylabel("dB")
    ax.set_title(f"{result.net}: {result.start} to {result.end}, {result.length * 1e3:.1f} mm", fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    return _png(fig)
