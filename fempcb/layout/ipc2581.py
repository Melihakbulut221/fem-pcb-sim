"""IPC-2581 (revisions A, B, C) reader.

IPC-2581 is the neutral XML exchange format that KiCad 8+, Altium Designer,
Cadence Allegro/OrCAD, Siemens Xpedition/PADS and Zuken CR-8000 can all
write, so it is the most dependable way to bring a board from any of them.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import numpy as np

from .geom import rotate
from .model import Component, Layout, Pad, Polygon, StackLayer, Track, Via

_UNITS = {"MILLIMETER": 1e-3, "MICRON": 1e-6, "INCH": 25.4e-3, "MILS": 25.4e-6, "MIL": 25.4e-6}
_COPPER = {"CONDUCTOR", "SIGNAL", "PLANE", "MIXED", "CONDFILM", "CONDFOIL", "CONDUCTIVE_ADHESIVE"}
_DIEL = {"DIELCORE", "DIELPREG", "DIELBASE", "DIELADHV", "DIELBOND", "DIELCOVERLAY"}


def _strip(root):
    for e in root.iter():
        if "}" in e.tag:
            e.tag = e.tag.split("}", 1)[1]


def _f(e, key, default=0.0):
    v = e.get(key)
    return float(v) if v not in (None, "") else default


def _curve(prev, e, u):
    """Sample a PolyStepCurve from ``prev`` to its end point."""
    x1, y1 = _f(e, "x") * u, _f(e, "y") * u
    cx, cy = _f(e, "centerX") * u, _f(e, "centerY") * u
    cw = e.get("clockwise", "false").lower() == "true"
    a0 = np.arctan2(prev[1] - cy, prev[0] - cx)
    a1 = np.arctan2(y1 - cy, x1 - cx)
    r = np.hypot(prev[0] - cx, prev[1] - cy)
    sweep = (a0 - a1) % (2 * np.pi) if cw else (a1 - a0) % (2 * np.pi)
    if sweep < 1e-9:
        sweep = 2 * np.pi
    n = max(2, int(np.ceil(np.rad2deg(sweep) / 7.5)))
    ang = a0 + (-1 if cw else 1) * sweep * np.linspace(0, 1, n + 1)[1:]
    pts = [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in ang]
    pts[-1] = (x1, y1)
    return pts


def _poly_points(poly, u):
    pts = []
    for e in poly:
        if e.tag in ("PolyBegin", "PolyStepSegment"):
            pts.append((_f(e, "x") * u, _f(e, "y") * u))
        elif e.tag == "PolyStepCurve" and pts:
            pts.extend(_curve(pts[-1], e, u))
    return np.array(pts, dtype=float).reshape(-1, 2)


class _Xf:
    """Placement transform: mirror, rotate, then translate."""

    def __init__(self, x=0.0, y=0.0, rot=0.0, mirror=False, scale=1.0):
        self.x, self.y, self.rot, self.mirror, self.scale = x, y, rot, mirror, scale

    @classmethod
    def of(cls, e, u):
        loc, xf = e.find("Location"), e.find("Xform")
        x = _f(loc, "x") * u if loc is not None else 0.0
        y = _f(loc, "y") * u if loc is not None else 0.0
        rot = _f(xf, "rotation") if xf is not None else 0.0
        mir = xf is not None and xf.get("mirror", "false").lower() == "true"
        if xf is not None:
            x += _f(xf, "xOffset") * u
            y += _f(xf, "yOffset") * u
        sc = _f(xf, "scale", 1.0) if xf is not None else 1.0
        return cls(x, y, rot, mir, sc if sc > 0 else 1.0)

    def pts(self, p):
        p = np.asarray(p, dtype=float).reshape(-1, 2) * self.scale
        px = -p[:, 0] if self.mirror else p[:, 0]
        rx, ry = rotate(px, p[:, 1], self.rot)
        return np.column_stack([rx + self.x, ry + self.y])


def read_ipc2581(path):
    """Read an IPC-2581 file into a :class:`fempcb.layout.Layout`."""
    root = ET.parse(path).getroot()
    _strip(root)
    if root.tag != "IPC-2581":
        raise ValueError(f"{path} is not an IPC-2581 file")
    lay = Layout(os.path.splitext(os.path.basename(path))[0])
    lay.source = "IPC-2581"
    ecad = root.find("Ecad")
    if ecad is None:
        raise ValueError("file has no Ecad section (no layout data)")
    header, cad = ecad.find("CadHeader"), ecad.find("CadData")
    u = _UNITS.get((header.get("units") if header is not None else "MILLIMETER").upper(), 1e-3)

    # dictionaries: id -> (element, unit factor)
    prims, line_w, fills, skipped = {}, {}, {}, {}
    content = root.find("Content")
    for d in content if content is not None else []:
        du = _UNITS.get(d.get("units", "MILLIMETER").upper(), 1e-3)
        if d.tag == "DictionaryLineDesc":
            for e in d.findall("EntryLineDesc"):
                ld = e.find("LineDesc")
                if ld is not None:
                    line_w[e.get("id")] = _f(ld, "lineWidth") * du
        elif d.tag == "DictionaryFillDesc":
            for e in d.findall("EntryFillDesc"):
                if e.find("FillDesc") is not None:
                    fills[e.get("id")] = e.find("FillDesc")
        elif d.tag in ("DictionaryStandard", "DictionaryUser"):
            for e in d:
                if len(e):
                    prims[e.get("id")] = (e[0], du)

    # materials
    spec = {}
    for s in header.findall("Spec") if header is not None else []:
        info = {}
        for d in s.findall("Dielectric"):
            p = d.find("Property")
            if p is not None and p.get("value"):
                info[d.get("type")] = float(p.get("value"))
        spec[s.get("name")] = info

    # layers and stackup
    func = {l.get("name"): (l.get("layerFunction", "").upper(), l.get("side", "").upper())
            for l in cad.findall("Layer")}
    spans = {}
    for l in cad.findall("Layer"):
        sp = l.find("Span")
        if sp is not None:
            spans[l.get("name")] = (sp.get("fromLayer"), sp.get("toLayer"))
    seq, ngrp = [], 0
    for st in cad.findall("Stackup"):
        groups = st.findall("StackupGroup")
        own = [len({sl.get("sequence") for sl in g.findall("StackupLayer")}) for g in groups]
        every = {sl.get("sequence") for g in groups for sl in g.findall("StackupLayer")}
        per_group = len(every) < sum(own)             # each group numbers its layers from the start again
        for grp in groups:
            ngrp += 1
            for sl in grp.findall("StackupLayer"):
                ref = sl.find("SpecRef")
                seq.append(((ngrp if per_group else 0, _f(sl, "sequence", len(seq))), sl.get("layerOrGroupRef"),
                            _f(sl, "thickness") * u, ref.get("id") if ref is not None else None))
    seq.sort(key=lambda t: t[0])
    for _, name, th, ref in seq:
        fn = func.get(name, ("", ""))[0]
        info = spec.get(ref, {})
        if fn in _COPPER:
            lay.stackup.append(StackLayer(name, "copper", th or 35e-6))
        elif fn in _DIEL or fn.startswith("DIEL"):
            lay.stackup.append(StackLayer(name, "dielectric", th or 0.2e-3,
                                          info.get("DIELECTRIC_CONSTANT", 4.3),
                                          info.get("LOSS_TANGENT", 0.02)))
        elif fn == "SOLDERMASK" and th > 0:
            lay.stackup.append(StackLayer(name, "mask", th, info.get("DIELECTRIC_CONSTANT", 3.3), 0.02))
    copper = [n for n, (fn, _) in func.items() if fn in _COPPER]
    if [l.name for l in lay.stackup if l.kind == "copper"] != copper or not lay.stackup:
        if lay.copper_layers and set(lay.copper_layers) <= set(copper):
            left = [n for n in copper if n not in lay.copper_layers]
            if left:
                lay.warnings.append("conductor layers outside the stackup were left out: " + ", ".join(left))
            copper = lay.copper_layers
        else:
            lay.stackup = []
            lay.default_stackup(copper)
    if not copper:
        raise ValueError("file has no conductor layers")

    steps = cad.findall("Step")
    if not steps:
        raise ValueError("file has no Step (no board data)")
    step = max(steps, key=lambda s: (sum(1 for _ in s.iter("Set")), (s.get("type") or "").upper() == "BOARD"))
    if len(steps) > 1:
        lay.warnings.append(f"{len(steps)} steps in the file, read {step.get('name')}")
    negative = {l.get("name") for l in cad.findall("Layer") if (l.get("polarity") or "").upper() == "NEGATIVE"}
    pin_net = {}
    for ln in root.iter("LogicalNet"):
        for pr in ln.findall("PinRef"):
            pin_net[(pr.get("componentRef"), pr.get("pin"))] = ln.get("name", "")
    prof = step.find("Profile")
    if prof is not None:
        for poly in prof.findall("Polygon"):
            lay.outline.append(_poly_points(poly, u))
        for cut in prof.findall("Cutout"):
            lay.outline.append(_poly_points(cut, u))

    # packages and components
    pkg_box = {}
    for pk in step.findall("Package"):
        out = pk.find("Outline")
        poly = out.find("Polygon") if out is not None else None
        if poly is not None:
            pkg_box[pk.get("name")] = _poly_points(poly, u)
    for c in step.findall("Component"):
        xf = _Xf.of(c, u)
        side = "bottom" if func.get(c.get("layerRef"), ("", ""))[1] == "BOTTOM" else "top"
        comp = Component(c.get("refDes"), c.get("part", ""), c.get("packageRef", ""),
                         xf.x, xf.y, xf.rot, side)
        box = pkg_box.get(c.get("packageRef"))
        if box is not None and len(box):
            b = xf.pts(box)
            comp.bbox = (b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max())
        lay.components[comp.ref] = comp

    pin_pads = {}        # (ref, pin) -> Pad
    via_pad = {}         # rounded (x, y) -> diameter
    holes = []           # (net, x, y, diameter, plating, drill layer)

    def hollow(e):
        fd = e.find("FillDesc")
        if fd is None:
            ref = e.find("FillDescRef")
            fd = fills.get(ref.get("id")) if ref is not None else None
        return fd is not None and (fd.get("fillProperty") or "").upper() == "HOLLOW"

    def width_of(e, eu=None, default=0.0):
        ld = e.find("LineDesc")
        if ld is not None:
            return _f(ld, "lineWidth") * (u if eu is None else eu)
        ref = e.find("LineDescRef")
        if ref is not None:
            return line_w.get(ref.get("id"), default)
        return default

    def add_shape(e, xf, eu, layer, net):
        """Copper drawn by a feature element (recursing through UserSpecial)."""
        tag = e.tag
        if tag in ("UserSpecial", "Features"):
            for c in e:
                add_shape(c, xf, eu, layer, net)
        elif tag in ("UserPrimitiveRef", "StandardPrimitiveRef"):
            prim = prims.get(e.get("id"))
            if prim:
                add_shape(prim[0], xf, prim[1], layer, net)
        elif tag == "Line":
            p = xf.pts([(_f(e, "startX") * eu, _f(e, "startY") * eu),
                        (_f(e, "endX") * eu, _f(e, "endY") * eu)])
            w = width_of(e, eu)
            if w > 0:
                lay.tracks.append(Track(layer, net, p[0, 0], p[0, 1], p[1, 0], p[1, 1], w))
        elif tag == "Arc":
            start = (_f(e, "startX") * eu, _f(e, "startY") * eu)
            fake = ET.Element("PolyStepCurve", {"x": e.get("endX"), "y": e.get("endY"),
                                                "centerX": e.get("centerX"), "centerY": e.get("centerY"),
                                                "clockwise": e.get("clockwise", "false")})
            p = xf.pts([start] + _curve(start, fake, eu))
            w = width_of(e, eu)
            for a, b in zip(p[:-1], p[1:]):
                if w > 0:
                    lay.tracks.append(Track(layer, net, a[0], a[1], b[0], b[1], w))
        elif tag == "Polyline":
            p = xf.pts(_poly_points(e, eu))
            w = width_of(e, eu)
            if w > 0:
                for a, b in zip(p[:-1], p[1:]):
                    lay.tracks.append(Track(layer, net, a[0], a[1], b[0], b[1], w))
        elif tag in ("Contour", "Polygon") and (hollow(e) or (e.find("Polygon") is not None
                                                               and hollow(e.find("Polygon")))):
            skipped["hollow"] = skipped.get("hollow", 0) + 1
        elif tag == "Contour":
            poly = e.find("Polygon")
            if poly is not None:
                pts = xf.pts(_poly_points(poly, eu))
                holes_ = [xf.pts(_poly_points(c, eu)) for c in e.findall("Cutout")]
                if len(pts) >= 3:
                    lay.polygons.append(Polygon(layer, net, pts, [h for h in holes_ if len(h) >= 3]))
        elif tag == "Polygon":
            pts = xf.pts(_poly_points(e, eu))
            if len(pts) >= 3:
                lay.polygons.append(Polygon(layer, net, pts))
        elif tag in ("Circle", "RectCenter", "RectRound", "RectCham", "Oval", "Donut",
                     "Octagon", "Hexagon", "Diamond", "Ellipse", "Butterfly", "Thermal"):
            shape, w, h = _std_shape(e, eu)
            lay.pads.append(Pad(net, [layer], xf.x, xf.y, shape, w, h, xf.rot))

    _PRIMS = ("Circle", "RectCenter", "RectRound", "RectCham", "Oval", "Donut", "Octagon", "Hexagon",
              "Diamond", "Ellipse", "Butterfly", "Thermal", "Contour", "UserSpecial")

    def add_pad(pad, layer, net, usage):
        xf = _Xf.of(pad, u)
        ref = pad.find("StandardPrimitiveRef")
        if ref is None:
            ref = pad.find("UserPrimitiveRef")
        prim = prims.get(ref.get("id")) if ref is not None else None
        if prim is None:                                    # the shape written in place
            prim = next(((c, u) for c in pad if c.tag in _PRIMS), None)
        shape, w, h, pts = "circle", 0.3e-3, 0.3e-3, None
        if prim is not None:
            pe, pu = prim
            if pe.tag == "UserSpecial" and len(pe) == 1:
                pe = pe[0]
            if pe.tag == "Contour" and pe.find("Polygon") is not None:
                pts = xf.pts(_poly_points(pe.find("Polygon"), pu))
                shape = "polygon"
                w = h = float(min(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
            elif pe.tag in ("UserSpecial", "Polyline", "Polygon"):   # drawn pieces: their bounding box
                box = []
                for c in (pe if pe.tag == "UserSpecial" else [pe]):
                    if c.tag == "Contour" and c.find("Polygon") is not None:
                        box.append(_poly_points(c.find("Polygon"), pu))
                    elif c.tag in ("Polyline", "Polygon"):
                        box.append(_poly_points(c, pu))
                    elif c.tag in _PRIMS:
                        _, cw, ch = _std_shape(c, pu)
                        cx, cy = _Xf.of(c, pu).x, _Xf.of(c, pu).y
                        box.append(np.array([[cx - cw / 2, cy - ch / 2], [cx + cw / 2, cy + ch / 2]]))
                box = [b for b in box if len(b)]
                if box:
                    allp = np.vstack(box)
                    (x0, y0), (x1, y1) = allp.min(0), allp.max(0)
                    pts = xf.pts([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
                    shape = "polygon"
                    w = h = float(min(x1 - x0, y1 - y0)) * xf.scale
                else:
                    skipped["pad shape"] = skipped.get("pad shape", 0) + 1
            else:
                shape, w, h = _std_shape(pe, pu)
                w, h = w * xf.scale, h * xf.scale
        else:
            skipped["pad shape"] = skipped.get("pad shape", 0) + 1
        pin = pad.find("PinRef")
        if pin is not None:
            key = (pin.get("componentRef"), pin.get("pin"))
            net = net or pin_net.get(key, "")
            for q in pin_pads.get(key, []):                 # the same pad on another layer
                if q.net == net and abs(q.x - xf.x) < 1e-6 and abs(q.y - xf.y) < 1e-6:
                    if layer not in q.layers:
                        q.layers.append(layer)
                    return
            p = Pad(net, [layer], xf.x, xf.y, shape, w, h, xf.rot, 0.0, key[0], key[1], pts)
            pin_pads.setdefault(key, []).append(p)
            lay.pads.append(p)
            if key[0] in lay.components:
                lay.components[key[0]].pads.append(p)
        elif usage == "VIA":
            via_pad[(round(xf.x, 7), round(xf.y, 7))] = (max(w, h), net)
        else:
            lay.pads.append(Pad(net, [layer], xf.x, xf.y, shape, w, h, xf.rot, points=pts))

    def net_name(net):
        net = net or ""
        return "" if net.upper().replace(" ", "").replace("_", "") in ("NONET", "NONE", "N/C") else net

    for ps in step.findall("PadStack"):                     # pad stacks placed in the step itself
        net = net_name(ps.get("net"))
        for lp in ps.findall("LayerPad"):
            if lp.get("layerRef") in copper:
                add_pad(lp, lp.get("layerRef"), net, "")
        for lh in ps.findall("LayerHole"):
            holes.append((net, _f(lh, "x") * u, _f(lh, "y") * u, _f(lh, "diameter") * u,
                          lh.get("platingStatus", "PLATED"), lh.get("layerRef")))

    for lf in step.findall("LayerFeature"):
        layer = lf.get("layerRef")
        fn = func.get(layer, ("", ""))[0]
        if fn == "DRILL" or layer in spans:
            for st in lf.findall("Set"):
                for hole in st.iter("Hole"):
                    holes.append((net_name(st.get("net")), _f(hole, "x") * u, _f(hole, "y") * u,
                                  _f(hole, "diameter") * u, hole.get("platingStatus", "PLATED"), layer))
            continue
        if layer not in copper:
            continue
        if layer in negative:
            lay.warnings.append(f"layer {layer} is drawn negative and was not read")
            continue
        for st in lf.findall("Set"):
            if (st.get("polarity") or "").upper() == "NEGATIVE":
                skipped["negative"] = skipped.get("negative", 0) + 1
                continue
            net = net_name(st.get("net"))
            usage = st.get("padUsage", "")
            for pad in st.findall("Pad"):
                add_pad(pad, layer, net, usage)
            for feats in st.findall("Features"):
                xf = _Xf.of(feats, u)
                for e in feats:
                    if e.tag not in ("Location", "Xform"):
                        add_shape(e, xf, u, layer, net)

    # drills: vias, and plated holes of component pins
    by_xy = {}
    for p in lay.pads:
        if p.ref:
            by_xy[(round(p.x, 6), round(p.y, 6))] = p
    for net, x, y, dia, plating, dlayer in holes:
        if plating.upper() == "NONPLATED":
            continue
        span = spans.get(dlayer, (copper[0], copper[-1]))
        span = tuple(s if s in copper else copper[0 if k == 0 else -1] for k, s in enumerate(span))
        pad = by_xy.get((round(x, 6), round(y, 6)))
        if pad is not None and plating.upper() != "VIA" and \
                (len(pad.layers) > 1 or span[0] == span[1] or len(copper) == 1):
            pad.drill = dia
            for l in lay.layers_between(*span):
                if l not in pad.layers:
                    pad.layers.append(l)
            continue
        size, vnet = via_pad.get((round(x, 7), round(y, 7)), (dia + 0.3e-3, ""))
        lay.vias.append(Via(net or vnet or (pad.net if pad is not None else ""), x, y, size, dia, span))

    for what, text in (("negative", "set(s) drawn negative (clearances) were left out"),
                       ("hollow", "unfilled outline(s) were left out"),
                       ("pad shape", "pad(s) have a shape that was not understood; 0.3 mm circles stand in")):
        if skipped.get(what):
            lay.warnings.append(f"{skipped[what]} {text}")
    for comp in lay.components.values():
        if comp.bbox is None and comp.pads:
            xs = [p.x for p in comp.pads]
            ys = [p.y for p in comp.pads]
            r = max(max(p.w, p.h) for p in comp.pads) / 2
            comp.bbox = (min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r)
    return lay


def _std_shape(e, u):
    t = e.tag
    if t == "Circle":
        d = _f(e, "diameter") * u
        return "circle", d, d
    if t == "Donut":
        d = _f(e, "outerDiameter") * u
        return "circle", d, d
    if t == "Oval":
        return "oval", _f(e, "width") * u, _f(e, "height") * u
    if t in ("RectCenter", "RectCham", "Diamond", "Ellipse"):
        return "rect", _f(e, "width") * u, _f(e, "height") * u
    if t == "RectRound":
        w, h, r = _f(e, "width") * u, _f(e, "height") * u, _f(e, "radius") * u
        if r >= 0.49 * min(w, h):
            return ("circle", w, h) if abs(w - h) < 1e-9 else ("oval", w, h)
        return "roundrect", w, h
    if t in ("Octagon", "Hexagon"):
        d = _f(e, "length") * u or _f(e, "width") * u
        return "circle", d, d
    d = _f(e, "outerDiameter") * u or _f(e, "diameter") * u or 0.3e-3
    return "circle", d, d
