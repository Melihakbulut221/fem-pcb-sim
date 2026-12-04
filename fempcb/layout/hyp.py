"""HyperLynx ``.hyp`` reader and writer.

``.hyp`` is the plain-text board format of Siemens HyperLynx.  KiCad
(File > Export > Hyperlynx) and Altium (File > Export > HyperLynx) write it,
so it is a second neutral route into this tool, and writing it lets a board
analysed here be opened in HyperLynx for a cross-check.
"""
from __future__ import annotations

import os
import re

import numpy as np

from .geom import chain_loops, polygon_area
from .model import Component, Layout, Pad, Polygon, StackLayer, Track, Via

_PARAM = re.compile(r'([A-Za-z_][\w?]*)\s*=\s*("([^"]*)"|[^\s(){}]+)')
OZ = 34.29e-6          # 1 oz/ft2 copper in metres (1.35 mil)


def _params(text):
    return {m.group(1).upper(): (m.group(3) if m.group(3) is not None else m.group(2))
            for m in _PARAM.finditer(text)}


def _blocks(text):
    """Parse into nested (header, records, children) blocks.  Brackets inside
    double quotes (net names such as ``"unconnected-(U1-Pad6)"``) are text."""
    pos, n = 0, len(text)

    def scan(stops):
        """Advance to the next character of ``stops`` outside quotes."""
        nonlocal pos
        quoted = False
        while pos < n:
            c = text[pos]
            if c == '"':
                quoted = not quoted
            elif c == "\n":
                quoted = False                 # a quote never spans lines
            elif not quoted and c in stops:
                return
            pos += 1

    def block():
        nonlocal pos
        start = pos
        scan("({}")
        header = text[start:pos].strip()
        records, children = [], []
        while pos < n:
            c = text[pos]
            if c == "(":
                pos += 1
                start = pos
                scan(")")
                if text[start:pos].strip():
                    records.append(text[start:pos].strip())
                pos += 1
            elif c == "{":
                pos += 1
                children.append(block())
            elif c == "}":
                pos += 1
                break
            else:
                pos += 1
        return header, records, children

    out = []
    while pos < n:
        if text[pos] == "{":
            pos += 1
            out.append(block())
        else:
            pos += 1
    return out


def _arc(x1, y1, x2, y2, xc, yc, clockwise=True):
    a1, a2 = np.arctan2(y1 - yc, x1 - xc), np.arctan2(y2 - yc, x2 - xc)
    r = np.hypot(x1 - xc, y1 - yc)
    sweep = (a1 - a2) % (2 * np.pi) if clockwise else (a2 - a1) % (2 * np.pi)
    if sweep < 1e-9:
        sweep = 2 * np.pi
    k = max(2, int(np.ceil(np.rad2deg(sweep) / 7.5)))
    ang = a1 + (-1 if clockwise else 1) * sweep * np.linspace(0, 1, k + 1)
    pts = [(xc + r * np.cos(t), yc + r * np.sin(t)) for t in ang]
    pts[0], pts[-1] = (x1, y1), (x2, y2)
    return pts


def read_hyp(path):
    """Read a HyperLynx board file into a :class:`fempcb.layout.Layout`."""
    with open(path, encoding="latin-1") as fh:
        text = fh.read()
    text = re.sub(r"^\s*\*.*$", "", text, flags=re.M)        # comment lines
    blocks = _blocks(text)
    if not blocks:
        raise ValueError(f"{path} is not a HyperLynx file")
    lay = Layout(os.path.splitext(os.path.basename(path))[0])
    lay.source = "HyperLynx"
    u, weight, english = 25.4e-3, False, True
    padstacks, edges, voids = {}, [], {}
    planes, loose_voids, lost = [], [], 0

    def f(d, k, default=0.0):
        try:
            return float(d.get(k, default)) * u
        except (TypeError, ValueError):
            return default

    for header, records, children in blocks:
        key = header.split("=", 1)[0].strip().upper()
        if key == "UNITS":
            body = header.upper()
            english = "ENGLISH" in body
            u = 25.4e-3 if english else 1e-2
            weight = "WEIGHT" in body
        elif key == "BOARD":
            for r in records:
                kind, p = r.split(None, 1)[0].upper(), _params(r)
                if kind == "PERIMETER_SEGMENT":
                    edges.append(np.array([[f(p, "X1"), f(p, "Y1")], [f(p, "X2"), f(p, "Y2")]]))
                elif kind == "PERIMETER_ARC":
                    edges.append(np.array(_arc(f(p, "X1"), f(p, "Y1"), f(p, "X2"), f(p, "Y2"),
                                               f(p, "XC"), f(p, "YC"), clockwise=False)))
        elif key == "STACKUP":
            k = 0
            for r in records:
                kind, p = r.split(None, 1)[0].upper(), _params(r)
                if kind in ("SIGNAL", "PLANE"):
                    # by weight: ounces per square foot, or grams per square centimetre
                    t = float(p.get("T", 0)) * ((OZ if english else 1.116e-3) if weight else u)
                    lay.stackup.append(StackLayer(p.get("L", f"L{len(lay.stackup)}"), "copper", t or 35e-6))
                    if kind == "PLANE":
                        planes.append(lay.stackup[-1].name)
                elif kind == "DIELECTRIC":
                    k += 1
                    er = float(p.get("C", p.get("ER", 4.3)))
                    lay.stackup.append(StackLayer(p.get("L", f"dielectric {k}"), "dielectric",
                                                  f(p, "T") or 0.2e-3, er, float(p.get("LT", 0.02))))
        elif key == "DEVICES":
            for r in records:
                p = _params(r)
                if "REF" in p:
                    lay.components[p["REF"]] = Component(p["REF"], p.get("VAL", p.get("NAME", "")),
                                                         p.get("PKG", ""))
        elif key == "PADSTACK":
            body = header.split("=", 1)[1]
            parts = [s.strip().strip('"') for s in body.split(",")]
            drill = float(parts[1]) * u if len(parts) > 1 and parts[1] else 0.0
            pads = {}
            for r in records:
                items = [s.strip().strip('"') for s in r.split(",")]
                if len(items) < 4 or (len(items) > 5 and items[5].upper() in ("A", "T")):
                    continue                      # antipads and thermal reliefs are not copper
                try:
                    pads[items[0]] = (int(float(items[1])), float(items[2]) * u, float(items[3]) * u,
                                      float(items[4]) if len(items) > 4 and items[4] else 0.0)
                except ValueError:
                    continue
            padstacks[parts[0]] = (drill, pads)

    # strip masks/outer dielectrics so the stack starts and ends with copper
    cu = [k for k, l in enumerate(lay.stackup) if l.kind == "copper"]
    if not cu:                                   # no STACKUP: the layers the nets name, evenly spaced
        names = list(dict.fromkeys(m.group(1) or m.group(2) for m in
                                   re.finditer(r'\bL\s*=\s*(?:"([^"]*)"|([^\s(){}]+))', text)))
        if not names:
            raise ValueError("file has no STACKUP and names no layer")
        lay.default_stackup(names)
    else:
        lay.stackup = lay.stackup[cu[0]:cu[-1] + 1]
    copper = lay.copper_layers
    by_lower = {c.lower(): c for c in copper}

    def on(p, key="L"):
        """Copper layer a record names (case of the name as in the stackup), or None."""
        return by_lower.get(str(p.get(key, "")).lower())

    def pads_lower(pads):
        return {k.lower(): v for k, v in pads.items()}

    def stack_layers(ps):
        drill, pads = ps
        out = []
        for name in copper:
            entry = pads.get(name) or pads_lower(pads).get(name.lower()) or pads.get("MDEF")
            if entry and entry[1] > 0:
                out.append((name, entry))
        return drill, out

    for header, records, children in blocks:
        if header.split("=", 1)[0].strip().upper() != "NET":
            continue
        net = header.split("=", 1)[1].strip().strip('"')
        if net == "NoNet":
            net = ""
        for r in records:
            kind, p = r.split(None, 1)[0].upper(), _params(r)
            if kind == "SEG" and on(p):
                lay.tracks.append(Track(on(p), net, f(p, "X1"), f(p, "Y1"), f(p, "X2"), f(p, "Y2"), f(p, "W")))
            elif kind == "ARC" and on(p):
                pts = _arc(f(p, "X1"), f(p, "Y1"), f(p, "X2"), f(p, "Y2"), f(p, "XC"), f(p, "YC"))
                for a, b in zip(pts[:-1], pts[1:]):
                    lay.tracks.append(Track(on(p), net, a[0], a[1], b[0], b[1], f(p, "W")))
            elif kind in ("VIA", "PIN"):
                ps = padstacks.get(p.get("P", ""))
                x, y = f(p, "X"), f(p, "Y")
                if ps is None:
                    if kind == "VIA" and "D" in p:        # deprecated inline via
                        lay.vias.append(Via(net, x, y, f(p, "S1X") or f(p, "S2X") or f(p, "S") or f(p, "D") * 2,
                                            f(p, "D"), (on(p, "L1") or copper[0], on(p, "L2") or copper[-1])))
                    else:
                        lost += 1
                    continue
                drill, layers = stack_layers(ps)
                if not layers:
                    lost += 1
                    continue
                names = [l for l, _ in layers]
                shape, sx, sy, ang = layers[0][1]
                if kind == "VIA":
                    lay.vias.append(Via(net, x, y, max(sx, sy), drill, (names[0], names[-1])))
                else:
                    ref, _, num = p.get("R", "").partition(".")
                    sh = ("circle" if abs(sx - sy) < 1e-9 else "oval") if shape in (0, 2) else "rect"
                    pad = Pad(net, names, x, y, sh, sx, sy, ang, drill, ref, num)
                    lay.pads.append(pad)
                    comp = lay.components.setdefault(ref, Component(ref))
                    comp.pads.append(pad)
        for cheader, crecords, _ in children:
            if not cheader.split():
                continue
            ckind = cheader.split(None, 1)[0].upper()
            p = _params(cheader)
            pts = [(f(p, "X"), f(p, "Y"))]
            for r in crecords:
                rk, q = r.split(None, 1)[0].upper(), _params(r)
                if rk == "LINE":
                    pts.append((f(q, "X"), f(q, "Y")))
                elif rk == "CURVE":
                    pts.extend(_arc(f(q, "X1"), f(q, "Y1"), f(q, "X2"), f(q, "Y2"), f(q, "XC"), f(q, "YC"),
                                    clockwise=False)[1:])
            arr = np.array(pts)
            if ckind != "POLYLINE" and len(arr) > 1 and np.allclose(arr[0], arr[-1]):
                arr = arr[:-1]
            if ckind == "POLYGON" and on(p) and len(arr) >= 3:
                poly = Polygon(on(p), net, arr)
                lay.polygons.append(poly)
                voids.setdefault(p.get("ID"), []).append(poly)
            elif ckind == "POLYVOID" and len(arr) >= 3:
                loose_voids.append((p.get("ID"), arr))       # its polygon may come later in the file
            elif ckind == "POLYLINE" and on(p):
                for a, b in zip(arr[:-1], arr[1:]):
                    lay.tracks.append(Track(on(p), net, a[0], a[1], b[0], b[1], f(p, "W")))

    for pid, arr in loose_voids:
        for poly in voids.get(pid, []):
            poly.holes.append(arr)
    if lost:
        lay.warnings.append(f"{lost} pin(s) or via(s) name a pad stack that is not in the file, or one with "
                            "no copper on a layer of the board, and were left out")
    bare = [n for n in planes if not any(q.layer == n for q in lay.polygons)]
    if bare:
        lay.warnings.append("plane layer(s) with no copper drawn in the file were left empty: "
                            + ", ".join(bare) + " (draw them as pours before the export)")
    lay.outline = chain_loops(edges, tol=2e-6)
    for comp in lay.components.values():
        if comp.pads:
            xs, ys = [q.x for q in comp.pads], [q.y for q in comp.pads]
            r = max(max(q.w, q.h) for q in comp.pads) / 2
            comp.bbox = (min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r)
            comp.x, comp.y = float(np.mean(xs)), float(np.mean(ys))
            comp.side = "bottom" if comp.pads[0].layers[0] == copper[-1] and len(copper) > 1 else "top"
    lay.components = {k: v for k, v in lay.components.items() if k}
    return lay


def write_hyp(layout, path):
    """Write a Layout as a HyperLynx ``.hyp`` file (inches)."""
    k = 1.0 / 25.4e-3
    n = lambda v: f"{v * k:.7f}"
    q = lambda s: '"' + str(s).replace('"', "'") + '"'
    out = ["{VERSION=2.14}", "{UNITS=ENGLISH LENGTH}", "{BOARD"]
    loops = layout.outline
    if not loops:
        x0, y0, x1, y1 = layout.bbox
        loops = [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])]
    for loop in loops:
        for a, b in zip(loop, np.roll(loop, -1, axis=0)):
            out.append(f"  (PERIMETER_SEGMENT X1={n(a[0])} Y1={n(a[1])} X2={n(b[0])} Y2={n(b[1])})")
    out += ["}", "{STACKUP"]
    for l in layout.stackup:
        if l.kind == "copper":
            out.append(f"  (SIGNAL T={n(l.thickness)} P=0 C=1.724e-8 L={q(l.name)} M=COPPER)")
        elif l.kind == "dielectric":
            out.append(f"  (DIELECTRIC T={n(l.thickness)} C={l.eps_r:g} L={q(l.name)} LT={l.tand:g})")
    out += ["}", "{DEVICES"]
    copper = layout.copper_layers
    for c in layout.components.values():
        layer = copper[-1] if c.side == "bottom" else copper[0]
        out.append(f"  (? REF={q(c.ref)} NAME={q(c.value or c.footprint or '?')} L={q(layer)})")
    out.append("}")

    stacks = {}

    def padstack(layers, shape, w, h, rot, drill):
        key = (tuple(layers), shape, round(w, 9), round(h, 9), round(rot, 3), round(drill, 9))
        if key not in stacks:
            stacks[key] = f"PS{len(stacks) + 1}"
        return stacks[key]

    nets = {}
    for t in layout.tracks:
        nets.setdefault(t.net, []).append(
            f"  (SEG X1={n(t.x0)} Y1={n(t.y0)} X2={n(t.x1)} Y2={n(t.y1)} W={n(t.width)} L={q(t.layer)})")
    for v in layout.vias:
        ps = padstack(layout.layers_between(*v.layers), 0, v.size, v.size, 0.0, v.drill)
        nets.setdefault(v.net, []).append(f"  (VIA X={n(v.x)} Y={n(v.y)} P={q(ps)})")
    for p in layout.pads:
        if p.shape == "polygon" and p.points is not None:
            w = float(np.ptp(p.points[:, 0]))
            h = float(np.ptp(p.points[:, 1]))
            cx, cy = p.points.mean(axis=0)
            ps = padstack(p.layers, 1, w, h, 0.0, p.drill)
            nets.setdefault(p.net, []).append(f"  (PIN X={n(cx)} Y={n(cy)} R={q(p.name)} P={q(ps)})")
            continue
        code = 0 if p.shape in ("circle", "oval") else 1
        ps = padstack(p.layers, code, p.w, p.h, p.rot, p.drill)
        nets.setdefault(p.net, []).append(f"  (PIN X={n(p.x)} Y={n(p.y)} R={q(p.name)} P={q(ps)})")
    pid = 0
    for poly in layout.polygons:
        pid += 1
        pts = poly.points
        lines = [f"  {{POLYGON L={q(poly.layer)} T=POUR W=0 ID={pid} X={n(pts[0, 0])} Y={n(pts[0, 1])}"]
        lines += [f"    (LINE X={n(x)} Y={n(y)})" for x, y in pts[1:]]
        lines.append(f"    (LINE X={n(pts[0, 0])} Y={n(pts[0, 1])})")
        lines.append("  }")
        for hole in poly.holes:
            lines.append(f"  {{POLYVOID ID={pid} X={n(hole[0, 0])} Y={n(hole[0, 1])}")
            lines += [f"    (LINE X={n(x)} Y={n(y)})" for x, y in hole[1:]]
            lines.append(f"    (LINE X={n(hole[0, 0])} Y={n(hole[0, 1])})")
            lines.append("  }")
        nets.setdefault(poly.net, []).extend(lines)

    for key, name in stacks.items():
        layers, shape, w, h, rot, drill = key
        out.append(f"{{PADSTACK={name}" + (f",{n(drill)}" if drill > 0 else ""))
        for l in layers:
            out.append(f"  ({q(l)},{shape},{n(w)},{n(h)},{rot:g})")
        out.append("}")
    for net, lines in nets.items():
        out.append(f"{{NET={q(net or 'NoNet')}")
        out.extend(lines)
        out.append("}")
    out.append("{END}")
    with open(path, "w", encoding="latin-1", errors="replace") as fh:
        fh.write("\n".join(out) + "\n")
    _ = polygon_area
