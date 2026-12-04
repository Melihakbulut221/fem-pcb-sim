"""KiCad ``.kicad_pcb`` reader (file format versions 6 to 10)."""
from __future__ import annotations

import os
import re

import numpy as np

from .geom import arc_points, chain_loops, rotate
from .model import Component, Layout, Pad, Polygon, StackLayer, Track, Via

MM = 1e-3
_TOKEN = re.compile(r'\(|\)|"(?:[^"\\]|\\.)*"|[^\s()]+')


def parse_sexpr(text):
    """Parse an S-expression into nested lists of strings."""
    stack, cur = [], []
    for m in _TOKEN.finditer(text):
        tok = m.group()
        if tok == "(":
            stack.append(cur)
            cur = []
        elif tok == ")":
            done = cur
            cur = stack.pop()
            cur.append(done)
        elif tok[0] == '"':
            cur.append(tok[1:-1].replace('\\"', '"').replace("\\\\", "\\"))
        else:
            cur.append(tok)
    if stack:
        raise ValueError("unbalanced parentheses")
    return cur[0] if cur else []


def _find(node, key):
    for c in node:
        if isinstance(c, list) and c and c[0] == key:
            return c
    return None


def _all(node, key):
    return [c for c in node if isinstance(c, list) and c and c[0] == key]


def _xy(node, key):
    c = _find(node, key)
    return (float(c[1]), -float(c[2])) if c else None   # flip y: KiCad draws downwards


def _pts(node):
    """Points of a (pts ...) list; arcs inside it are sampled."""
    pts = _find(node, "pts")
    out = []
    for c in pts[1:] if pts else []:
        if not isinstance(c, list):
            continue
        if c[0] == "xy":
            out.append((float(c[1]), -float(c[2])))
        elif c[0] == "arc":
            out.extend(arc_points(_xy(c, "start"), _xy(c, "mid"), _xy(c, "end")))
    return np.array(out, dtype=float).reshape(-1, 2) * MM


class _Nets:
    """Net lookup: v6-v9 use numbers declared at top level, v10 uses names."""

    def __init__(self, root):
        self.by_code = {}
        for c in _all(root, "net"):
            if len(c) >= 3:
                self.by_code[c[1]] = c[2]

    def of(self, node):
        c = _find(node, "net")
        if c is None or len(c) < 2:
            return ""
        if len(c) >= 3:
            return c[2]
        return self.by_code.get(c[1], c[1])


def _layer(node, copper):
    """Layer of an item: ``(layer X)``, or the copper one of ``(layers X "F.Mask")``
    that KiCad 9 writes for copper with a solder-mask opening."""
    c = _find(node, "layer")
    if c is not None and len(c) > 1:
        return c[1]
    names = (_find(node, "layers") or [])[1:]
    return next((n for n in names if n in copper or n == "Edge.Cuts"), names[0] if names else "")


def _bezier(p, n=24):
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    p = np.asarray(p, dtype=float)
    return (1 - t)**3 * p[0] + 3 * (1 - t)**2 * t * p[1] + 3 * (1 - t) * t**2 * p[2] + t**3 * p[3]


def _expand_layers(names, copper, through=False):
    out = []
    for nm in names:
        if nm in ("*.Cu", "F&B.Cu"):
            out.extend(copper if nm == "*.Cu" or through else [copper[0], copper[-1]])
        elif nm in copper:
            out.append(nm)
    seen = []
    for nm in out:
        if nm not in seen:
            seen.append(nm)
    return seen


def read_kicad(path):
    """Read a KiCad board into a :class:`fempcb.layout.Layout`."""
    with open(path, encoding="utf-8-sig") as fh:
        root = parse_sexpr(fh.read())
    if not root or root[0] != "kicad_pcb":
        raise ValueError(f"{path} is not a KiCad board file")
    try:
        return _read(root, path)
    except (TypeError, IndexError, AttributeError) as exc:
        ver = _find(root, "version")
        old = ver is not None and len(ver) > 1 and ver[1].isdigit() and int(ver[1]) < 20211014
        raise ValueError(f"{path} could not be read ({type(exc).__name__}: {exc})"
                         + (": it was saved by KiCad 5 or older, open and save it in a current KiCad"
                            if old or _find(root, "module") else "")) from None


def _read(root, path):
    lay = Layout(os.path.splitext(os.path.basename(path))[0])
    lay.source = "KiCad"
    lay.y_down = True
    nets = _Nets(root)

    # copper layer order: F.Cu, inner layers by number, B.Cu
    declared = [(c[1], c[0]) for c in _find(root, "layers")[1:] if isinstance(c, list) and c[1].endswith(".Cu")]
    order = {"F.Cu": -1, "B.Cu": 10**6}
    copper = sorted((nm for nm, _ in declared),
                    key=lambda nm: order.get(nm, int(re.sub(r"\D", "", nm) or 0)))

    setup = _find(root, "setup") or []
    stack = _find(setup, "stackup")
    if stack:
        parts = []
        for l in _all(stack, "layer"):                       # a dielectric may be several sheets
            cuts = [k for k, c in enumerate(l) if c == "addsublayer"] + [len(l)]
            parts.append(l[:cuts[0]])
            typ0 = _find(l, "type")
            for k, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
                parts.append(["layer", f"{l[1]} ({k + 2})"] + ([typ0] if typ0 else []) + l[a + 1:b])
        for l in parts:
            typ = (_find(l, "type") or ["", ""])[1].lower()
            th = _find(l, "thickness")
            th = float(th[1]) * MM if th else 0.0
            if typ == "copper":
                lay.stackup.append(StackLayer(l[1], "copper", th or 35e-6))
            elif typ in ("core", "prepreg"):
                er, td, mat = _find(l, "epsilon_r"), _find(l, "loss_tangent"), _find(l, "material")
                lay.stackup.append(StackLayer(l[1], "dielectric", th or 0.2e-3,
                                              float(er[1]) if er else 4.3,
                                              float(td[1]) if td else 0.02, mat[1] if mat else ""))
            elif "mask" in typ and th:
                er = _find(l, "epsilon_r")
                lay.stackup.append(StackLayer(l[1], "mask", th, float(er[1]) if er else 3.3, 0.02))
    if [l.name for l in lay.stackup if l.kind == "copper"] != copper:
        general = _find(root, "general") or []
        th = _find(general, "thickness")
        lay.default_stackup(copper, float(th[1]) * MM if th else 1.6e-3)

    edges = []   # Edge.Cuts pieces as polylines
    counts = {}

    def graphic(node, origin=(0.0, 0.0), rot=0.0, net=None):
        """Handle gr_* / fp_* drawing items (copper shapes and the outline)."""
        kind = node[0][3:]
        layer = _layer(node, copper)
        is_edge = layer == "Edge.Cuts"
        if not is_edge and layer not in copper:
            return
        if kind == "text":
            counts["text"] = counts.get("text", 0) + 1
            return

        def tr(p):   # footprint-local (already y-flipped) -> board
            x, y = rotate(p[0], p[1], rot)
            return (x + origin[0] / MM, y + origin[1] / MM)

        if kind == "line":
            pl = [tr(_xy(node, "start")), tr(_xy(node, "end"))]
        elif kind == "rect":
            (x0, y0), (x1, y1) = _xy(node, "start"), _xy(node, "end")
            pl = [tr(p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
        elif kind == "arc" and _find(node, "mid") is None and _find(node, "angle") is not None:
            c, a0 = _xy(node, "start"), _xy(node, "end")         # KiCad 5: centre, start point, angle
            sweep = -np.radians(float(_find(node, "angle")[1]))
            t = np.arctan2(a0[1] - c[1], a0[0] - c[0]) + sweep * np.linspace(0, 1, max(3, int(abs(sweep) / 0.13) + 2))
            r = np.hypot(a0[0] - c[0], a0[1] - c[1])
            pl = [tr((c[0] + r * np.cos(q), c[1] + r * np.sin(q))) for q in t]
        elif kind == "arc":
            pl = [tr(p) for p in arc_points(_xy(node, "start"), _xy(node, "mid"), _xy(node, "end"),
                                            include_ends=True)]
        elif kind == "curve":
            p = _pts(node) / MM
            if len(p) != 4:
                return
            pl = [tr(q) for q in _bezier(p)]
        elif kind == "circle":
            c, e = _xy(node, "center"), _xy(node, "end")
            r = np.hypot(e[0] - c[0], e[1] - c[1])
            a = np.linspace(0, 2 * np.pi, 49)
            pl = [tr((c[0] + r * np.cos(t), c[1] + r * np.sin(t))) for t in a]
        elif kind == "poly":
            p = _pts(node) / MM
            pl = [tr(q) for q in p] + ([tr(p[0])] if len(p) else [])
        else:
            return
        pl = np.array(pl) * MM
        if is_edge:
            edges.append(pl)
            return
        name = net if net is not None else nets.of(node)
        fill = _find(node, "fill")
        filled = fill is not None and len(fill) > 1 and fill[1] not in ("no", "none")
        closed = kind in ("rect", "circle", "poly")
        w = _find(node, "stroke")
        w = _find(w, "width") if w else _find(node, "width")
        w = float(w[1]) * MM if w and len(w) > 1 else 0.0
        if closed and filled:
            lay.polygons.append(Polygon(layer, name, pl[:-1]))
        if not (closed and filled) or w > 0:                 # the stroke of a filled shape is copper too
            if w > 0:
                for a, b in zip(pl[:-1], pl[1:]):
                    lay.tracks.append(Track(layer, name, a[0], a[1], b[0], b[1], w))

    for node in root[1:]:
        if not isinstance(node, list) or not node:
            continue
        kind = node[0]
        if kind == "segment":
            (x0, y0), (x1, y1) = _xy(node, "start"), _xy(node, "end")
            lay.tracks.append(Track(_layer(node, copper), nets.of(node), x0 * MM, y0 * MM,
                                    x1 * MM, y1 * MM, float(_find(node, "width")[1]) * MM))
        elif kind == "arc":
            pts = arc_points(_xy(node, "start"), _xy(node, "mid"), _xy(node, "end"), include_ends=True)
            w, layer, net = float(_find(node, "width")[1]) * MM, _layer(node, copper), nets.of(node)
            for a, b in zip(pts[:-1], pts[1:]):
                lay.tracks.append(Track(layer, net, a[0] * MM, a[1] * MM, b[0] * MM, b[1] * MM, w))
        elif kind == "via":
            x, y = _xy(node, "at")
            ls = _expand_layers(_find(node, "layers")[1:], copper)
            drill = _find(node, "drill")
            if _find(node, "padstack"):
                counts["padstack"] = counts.get("padstack", 0) + 1
            lay.vias.append(Via(nets.of(node), x * MM, y * MM, float(_find(node, "size")[1]) * MM,
                                float(drill[1]) * MM if drill else 0.3e-3, (ls[0], ls[-1])))
        elif kind == "zone":
            net = nets.of(node)
            nm = _find(node, "net_name")
            if nm and len(nm) > 1 and not net:
                net = nm[1]
            fills = _all(node, "filled_polygon")
            if not fills and not _find(node, "keepout") and net:
                counts["unfilled"] = counts.get("unfilled", 0) + 1
            for fp in fills:
                pts = _pts(fp)
                if len(pts) >= 3:
                    lay.polygons.append(Polygon(_layer(fp, copper) or _layer(node, copper), net, pts))
        elif kind.startswith("gr_"):
            graphic(node)
        elif kind in ("footprint", "module"):
            _footprint(node, lay, nets, copper, graphic, counts)

    lay.outline = chain_loops(edges, tol=2e-6)
    if not lay.outline:
        lay.warnings.append("no closed Edge.Cuts outline: using the bounding box of the copper")
    else:
        length = lambda q: float(np.hypot(*np.diff(q, axis=0).T).sum())
        drawn = sum(length(e) for e in edges)
        kept = sum(length(np.vstack([o, o[:1]])) for o in lay.outline)
        if kept < 0.97 * drawn:
            lay.warnings.append("part of the Edge.Cuts drawing is not a closed loop and was left out: "
                                "check that the board outline in the report is the real one")
    for key, text in (("unfilled", "zone(s) are not filled: open the board in KiCad, press B, then save"),
                      ("text", "text(s) on copper layers were left out"),
                      ("padstack", "pad(s) or via(s) have another size on inner or back layers; "
                                   "the front one is used on every layer")):
        if counts.get(key):
            lay.warnings.append(f"{counts[key]} {text}")
    return lay


def _footprint(node, lay, nets, copper, graphic, counts):
    at = _find(node, "at")
    fx, fy = float(at[1]) * MM, -float(at[2]) * MM
    frot = float(at[3]) if len(at) > 3 else 0.0
    side = "bottom" if (_find(node, "layer") or ["", "F.Cu"])[1] == "B.Cu" else "top"
    ref = value = ""
    for p in _all(node, "property"):
        if p[1] == "Reference":
            ref = p[2]
        elif p[1] == "Value":
            value = p[2]
    for p in _all(node, "fp_text"):       # KiCad 6/7
        if p[1] == "reference":
            ref = p[2]
        elif p[1] == "value":
            value = p[2]
    comp = Component(ref, value, node[1], fx, fy, frot, side)

    for p in _all(node, "pad"):
        pat = _find(p, "at")
        lx, ly = float(pat[1]), -float(pat[2])
        prot = float(pat[3]) if len(pat) > 3 else 0.0     # absolute pad angle
        dx, dy = rotate(lx, ly, frot)
        x, y = fx + dx * MM, fy + dy * MM
        size = _find(p, "size")
        w, h = float(size[1]) * MM, float(size[2]) * MM
        layers = _expand_layers(_find(p, "layers")[1:], copper, through=p[2] == "thru_hole")
        shape = p[3]
        drill = _find(p, "drill")
        d = 0.0
        if drill:
            nums = [float(v) for v in drill[1:] if isinstance(v, str) and _is_num(v)]
            d = min(nums) * MM if nums else 0.0
            off = _find(drill, "offset")
            if off is not None and len(off) > 2:             # the copper sits beside the hole
                ox, oy = rotate(float(off[1]), -float(off[2]), prot)
                x, y = x + ox * MM, y + oy * MM
        if _find(p, "padstack"):
            counts["padstack"] = counts.get("padstack", 0) + 1
        rr = _find(p, "roundrect_rratio")
        if shape == "roundrect" and rr is not None and float(rr[1]) >= 0.49:
            shape = "circle" if abs(w - h) < 1e-9 else "oval"
        pts = None
        extra, strokes = [], []
        if shape == "custom":
            # the anchor is the pad itself; the drawn outlines are extra copper of the same net
            prim = _find(p, "primitives")
            def place(loc):
                loc = np.asarray(loc, dtype=float).reshape(-1, 2)
                rx, ry = rotate(loc[:, 0], loc[:, 1], prot)
                return np.column_stack([x + rx, y + ry])

            for g in (prim[1:] if prim else []):
                if not isinstance(g, list) or not g:
                    continue
                gw = _find(g, "width")
                gw = float(gw[1]) * MM if gw and len(gw) > 1 else 0.0
                line = None
                if g[0] == "gr_poly":
                    loc = _pts(g)
                    if len(loc) >= 3:
                        extra.append(place(loc))
                        line = np.vstack([loc, loc[:1]])
                elif g[0] == "gr_rect":
                    (x0, y0), (x1, y1) = _xy(g, "start"), _xy(g, "end")
                    loc = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) * MM
                    extra.append(place(loc))
                    line = np.vstack([loc, loc[:1]])
                elif g[0] == "gr_circle":
                    c, e = _xy(g, "center"), _xy(g, "end")
                    r = np.hypot(e[0] - c[0], e[1] - c[1]) * MM + gw / 2
                    a = np.linspace(0, 2 * np.pi, 33)[:-1]
                    extra.append(place(np.column_stack([c[0] * MM + r * np.cos(a), c[1] * MM + r * np.sin(a)])))
                elif g[0] == "gr_line":
                    line = np.array([_xy(g, "start"), _xy(g, "end")]) * MM
                elif g[0] == "gr_arc" and _find(g, "mid") is not None:
                    line = np.array(arc_points(_xy(g, "start"), _xy(g, "mid"), _xy(g, "end"),
                                               include_ends=True)) * MM
                if line is not None and gw > 0:
                    strokes.append((place(line), gw))
            opt = _find(p, "options")
            anchor = _find(opt, "anchor") if opt else None
            shape = "circle" if anchor and anchor[1] == "circle" else "rect"
        elif shape == "trapezoid":
            shape = "rect"
        if p[2] == "np_thru_hole" or not layers:
            continue
        for name in layers:
            for outline in extra:
                lay.polygons.append(Polygon(name, nets.of(p), outline))
            for line, gw in strokes:
                for a, b in zip(line[:-1], line[1:]):
                    lay.tracks.append(Track(name, nets.of(p), a[0], a[1], b[0], b[1], gw))
        pad = Pad(nets.of(p), layers, x, y, shape, w, h, prot, d, ref, p[1], pts)
        lay.pads.append(pad)
        comp.pads.append(pad)

    # body box: courtyard if present, else the pads
    box = []
    for k in ("fp_rect", "fp_line", "fp_poly", "fp_circle", "fp_arc", "fp_curve", "fp_text"):
        for g in _all(node, k):
            layer = _layer(g, copper)
            if layer.endswith(".CrtYd"):
                pts = [_xy(g, "start"), _xy(g, "end"), _xy(g, "center")]
                pts = [q for q in pts if q] + [tuple(q / MM) for q in _pts(g)]
                for q in pts:
                    dx, dy = rotate(q[0], q[1], frot)
                    box.append((fx + dx * MM, fy + dy * MM))
            elif layer in copper or layer == "Edge.Cuts":
                net = comp.pads[0].net if (comp.pads and layer in copper
                                           and len({q.net for q in comp.pads}) == 1) else None
                graphic(["gr_" + k[3:]] + g[1:], origin=(fx, fy), rot=frot, net=net)
    if not box:
        for q in comp.pads:
            r = 0.5 * max(q.w, q.h)
            box += [(q.x - r, q.y - r), (q.x + r, q.y + r)]
    if box:
        b = np.array(box)
        comp.bbox = (b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max())
    if ref:
        if ref in lay.components:
            lay.warnings.append(f"duplicate reference {ref}")
        lay.components[ref] = comp


def _is_num(s):
    try:
        float(s)
        return True
    except ValueError:
        return False
