"""Neutral board model that every importer fills in.

All lengths are metres, angles degrees counter-clockwise, and y points up
(importers flip the y axis of formats that draw downwards).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class StackLayer:
    name: str
    kind: str                 # "copper", "dielectric" or "mask"
    thickness: float
    eps_r: float = 4.3
    tand: float = 0.02
    material: str = ""


@dataclass
class Track:
    layer: str
    net: str
    x0: float
    y0: float
    x1: float
    y1: float
    width: float

    @property
    def length(self):
        return float(np.hypot(self.x1 - self.x0, self.y1 - self.y0))


@dataclass
class Polygon:
    layer: str
    net: str
    points: np.ndarray                       # (n, 2) outline, even-odd fill
    holes: list = field(default_factory=list)


@dataclass
class Pad:
    net: str
    layers: list                             # copper layer names
    x: float
    y: float
    shape: str                               # circle, rect, oval, roundrect, polygon
    w: float
    h: float
    rot: float = 0.0
    drill: float = 0.0
    ref: str = ""
    number: str = ""
    points: np.ndarray = None                # absolute outline for shape == "polygon"

    @property
    def name(self):
        return f"{self.ref}.{self.number}"


@dataclass
class Via:
    net: str
    x: float
    y: float
    size: float
    drill: float
    layers: tuple                            # (first copper layer, last copper layer)


@dataclass
class Component:
    ref: str
    value: str = ""
    footprint: str = ""
    x: float = 0.0
    y: float = 0.0
    rot: float = 0.0
    side: str = "top"
    bbox: tuple = None                       # (x0, y0, x1, y1)
    pads: list = field(default_factory=list)


class Layout:
    """A routed board: stackup, copper, drills and parts."""

    def __init__(self, name=""):
        self.name = name
        self.source = ""
        self.y_down = False          # the file counts y downwards (KiCad): places are printed its way
        self.stackup: list[StackLayer] = []
        self.outline: list[np.ndarray] = []      # closed loops, largest is the board edge
        self.tracks: list[Track] = []
        self.polygons: list[Polygon] = []
        self.pads: list[Pad] = []
        self.vias: list[Via] = []
        self.components: dict[str, Component] = {}
        self.warnings: list[str] = []

    # ------------------------------------------------------------- stackup
    @property
    def copper_layers(self):
        return [l.name for l in self.stackup if l.kind == "copper"]

    def layer(self, name):
        for l in self.stackup:
            if l.name == name:
                return l
        raise KeyError(f"no layer {name!r}")

    @property
    def thickness(self):
        return float(sum(l.thickness for l in self.stackup if l.kind != "mask"))

    def layer_z(self):
        """Mid-height of each copper layer measured down from the top copper."""
        z, out = 0.0, {}
        for l in self.stackup:
            if l.kind == "mask":
                continue
            if l.kind == "copper":
                out[l.name] = z + l.thickness / 2
            z += l.thickness
        return out

    def layers_between(self, first, last):
        """Copper layers from ``first`` to ``last`` inclusive, in stack order."""
        names = self.copper_layers
        i, j = sorted((names.index(first), names.index(last)))
        return names[i:j + 1]

    def default_stackup(self, layer_names, board_thickness=1.6e-3, copper=35e-6):
        """Evenly spaced FR-4 stackup for files that carry none."""
        n = len(layer_names)
        gap = (board_thickness - n * copper) / max(n - 1, 1)
        self.stackup = []
        for k, nm in enumerate(layer_names):
            self.stackup.append(StackLayer(nm, "copper", copper))
            if k < n - 1:
                self.stackup.append(StackLayer(f"dielectric {k + 1}", "dielectric", gap))
        if n == 1:                                          # a single-sided board still has its laminate
            self.stackup.append(StackLayer("dielectric 1", "dielectric", board_thickness - copper))
        self.warnings.append("file has no stackup: assumed evenly spaced FR-4, 35 um copper")

    # ---------------------------------------------------------------- nets
    @property
    def nets(self):
        names = {t.net for t in self.tracks} | {p.net for p in self.polygons}
        names |= {p.net for p in self.pads} | {v.net for v in self.vias}
        names.discard("")
        return sorted(names)

    def net_pads(self, net):
        return [p for p in self.pads if p.net == net]

    def find_pads(self, spec, net=None):
        """Pads named by ``"U1"`` (all pads of the part), ``"U1.3"`` or
        ``"U1.3,4,5"``; optionally restricted to a net."""
        ref, _, nums = spec.partition(".")
        wanted = set(n.strip() for n in nums.split(",")) if nums else None
        out = [p for p in self.pads if p.ref == ref and (wanted is None or p.number in wanted)
               and (net is None or p.net == net)]
        if not out:
            raise KeyError(f"no pad matches {spec!r}" + (f" on net {net!r}" if net else ""))
        return out

    # ------------------------------------------------------------ geometry
    @property
    def bbox(self):
        if self.outline:
            pts = np.vstack(self.outline)
        else:
            chunks = [p.points for p in self.polygons]
            chunks += [np.array([[t.x0, t.y0], [t.x1, t.y1]]) for t in self.tracks]
            chunks += [np.array([[p.x, p.y]]) for p in self.pads]
            if not chunks:
                raise ValueError("layout is empty")
            pts = np.vstack(chunks)
        return (float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()))

    def net_stats(self):
        """Per net: track length, pad count, via count, layers used."""
        stats = {}

        def get(n):
            return stats.setdefault(n, {"length": 0.0, "tracks": 0, "pads": 0, "vias": 0,
                                        "polygons": 0, "layers": set()})
        for t in self.tracks:
            s = get(t.net)
            s["length"] += t.length
            s["tracks"] += 1
            s["layers"].add(t.layer)
        for p in self.polygons:
            s = get(p.net)
            s["polygons"] += 1
            s["layers"].add(p.layer)
        for p in self.pads:
            get(p.net)["pads"] += 1
        for v in self.vias:
            get(v.net)["vias"] += 1
        stats.pop("", None)
        return stats

    def summary(self):
        x0, y0, x1, y1 = self.bbox
        cu = self.copper_layers
        lines = [f"{self.name}: {(x1 - x0) * 1e3:.1f} x {(y1 - y0) * 1e3:.1f} mm, "
                 f"{len(cu)} copper layers, {self.thickness * 1e3:.2f} mm thick",
                 f"{len(self.nets)} nets, {len(self.tracks)} track segments, "
                 f"{len(self.polygons)} copper polygons, {len(self.vias)} vias, "
                 f"{len(self.pads)} pads, {len(self.components)} components"]
        for l in self.stackup:
            if l.kind == "copper":
                lines.append(f"  {l.name:<12} copper     {l.thickness * 1e6:6.1f} um")
            elif l.kind == "dielectric":
                lines.append(f"  {l.name:<12} dielectric {l.thickness * 1e6:6.1f} um  er {l.eps_r:g}")
        lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)
