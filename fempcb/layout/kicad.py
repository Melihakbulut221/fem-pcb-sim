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


def _expand_layers(names, copper):
    out = []
    for nm in names:
        if nm in ("*.Cu", "F&B.Cu"):
            out.extend(copper if nm == "*.Cu" else [copper[0], copper[-1]])
        elif nm in copper:
            out.append(nm)
    seen = []
    for nm in out:
        if nm not in seen:
            seen.append(nm)
    return seen


def read_kicad(path):
    """Read a KiCad board into a :class:`fempcb.layout.Layout`."""
    with open(path, encoding="utf-8") as fh:
        root = parse_sexpr(fh.read())
    if not root or root[0] != "kicad_pcb":
        raise ValueError(f"{path} is not a KiCad board file")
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
        for l in _all(stack, "layer"):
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

    def graphic(node, origin=(0.0, 0.0), rot=0.0, net=None):
        """Handle gr_* / fp_* drawing items (copper shapes and the outline)."""
        kind = node[0][3:]
        layer = (_find(node, "layer") or ["", ""])[1]
        is_edge = layer == "Edge.Cuts"
        if not is_edge and layer not in copper:
            return

        def tr(p):   # footprint-local (already y-flipped) -> board
            x, y = rotate(p[0], p[1], rot)
            return (x + origin[0] / MM, y + origin[1] / MM)

        if kind == "line":
            pl = [tr(_xy(node, "start")), tr(_xy(node, "end"))]
        elif kind == "rect":
            (x0, y0), (x1, y1) = _xy(node, "start"), _xy(node, "end")
            pl = [tr(p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
        elif kind == "arc":
            pl = [tr(p) for p in arc_points(_xy(node, "start"), _xy(node, "mid"), _xy(node, "end"),
                                            include_ends=True)]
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
        if closed and filled:
            lay.polygons.append(Polygon(layer, name, pl[:-1]))
        else:
            w = _find(node, "stroke")
            w = _find(w, "width") if w else _find(node, "width")
            w = float(w[1]) * MM if w else 0.0
            if w > 0:
                for a, b in zip(pl[:-1], pl[1:]):
                    lay.tracks.append(Track(layer, name, a[0], a[1], b[0], b[1], w))

    for node in root[1:]:
        if not isinstance(node, list) or not node:
            continue
        kind = node[0]
        if kind == "segment":
            (x0, y0), (x1, y1) = _xy(node, "start"), _xy(node, "end")
            lay.tracks.append(Track(_find(node, "layer")[1], nets.of(node), x0 * MM, y0 * MM,
                                    x1 * MM, y1 * MM, float(_find(node, "width")[1]) * MM))
        elif kind == "arc":
            pts = arc_points(_xy(node, "start"), _xy(node, "mid"), _xy(node, "end"), include_ends=True)
            w, layer, net = float(_find(node, "width")[1]) * MM, _find(node, "layer")[1], nets.of(node)
            for a, b in zip(pts[:-1], pts[1:]):
                lay.tracks.append(Track(layer, net, a[0] * MM, a[1] * MM, b[0] * MM, b[1] * MM, w))
        elif kind == "via":
            x, y = _xy(node, "at")
            ls = _expand_layers(_find(node, "layers")[1:], copper)
            drill = _find(node, "drill")
            lay.vias.append(Via(nets.of(node), x * MM, y * MM, float(_find(node, "size")[1]) * MM,
                                float(drill[1]) * MM if drill else 0.3e-3, (ls[0], ls[-1])))
        elif kind == "zone":
            net = nets.of(node)
            nm = _find(node, "net_name")
            if nm and len(nm) > 1 and not net:
                net = nm[1]
            for fp in _all(node, "filled_polygon"):
                pts = _pts(fp)
                if len(pts) >= 3:
                    lay.polygons.append(Polygon(_find(fp, "layer")[1], net, pts))
        elif kind.startswith("gr_"):
            graphic(node)
        elif kind in ("footprint", "module"):
            _footprint(node, lay, nets, copper, graphic)

    lay.outline = chain_loops(edges, tol=2e-6)
    if not lay.outline:
        lay.warnings.append("no closed Edge.Cuts outline: using the bounding box of the copper")
    if not any(p.layer for p in lay.polygons) and any(_all(root, "zone")):
        lay.warnings.append("zones are not filled: open the board in KiCad and press B, then save")
    return lay


def _footprint(node, lay, nets, copper, graphic):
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
        layers = _expand_layers(_find(p, "layers")[1:], copper)
        shape = p[3]
        drill = _find(p, "drill")
        d = 0.0
        if drill:
            nums = [float(v) for v in drill[1:] if isinstance(v, str) and _is_num(v)]
            d = min(nums) * MM if nums else 0.0
        pts = None
        extra = []
        if shape == "custom":
            # the anchor is the pad itself; the drawn outlines are extra copper of the same net
            prim = _find(p, "primitives")
            for poly in (_all(prim, "gr_poly") if prim else []):
                loc = _pts(poly)
                if len(loc) >= 3:
                    rx, ry = rotate(loc[:, 0], loc[:, 1], prot)
                    extra.append(np.column_stack([x + rx, y + ry]))
            opt = _find(p, "options")
            anchor = _find(opt, "anchor") if opt else None
            shape = "circle" if anchor and anchor[1] == "circle" else "rect"
        elif shape == "trapezoid":
            shape = "rect"
        if p[2] == "np_thru_hole" or not layers:
            continue
        for outline in extra:
            for name in layers:
                lay.polygons.append(Polygon(name, nets.of(p), outline))
        pad = Pad(nets.of(p), layers, x, y, shape, w, h, prot, d, ref, p[1], pts)
        lay.pads.append(pad)
        comp.pads.append(pad)

    # body box: courtyard if present, else the pads
    box = []
    for k in ("fp_rect", "fp_line", "fp_poly", "fp_circle"):
        for g in _all(node, k):
            layer = (_find(g, "layer") or ["", ""])[1]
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
