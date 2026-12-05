"""Altium Designer ``.PcbDoc`` reader: binary (OLE2 compound file) and ASCII.

The binary layout is not published; this follows the structure documented
by KiCad's and pcb-rnd's importers.  Tracks, arcs, fills, vias, pads, poured
regions, nets, components, the board outline and the layer stack are read.
Internal *plane* layers are stored as negatives in Altium; they are imported
as solid copper on the board outline with a warning.

For a design that this reader does not handle, export IPC-2581 from Altium
(File > Fabrication Outputs > IPC-2581) and use :func:`read_ipc2581`.
"""
from __future__ import annotations

import os
import struct

import numpy as np

from .geom import arc_center_points, chain_loops, rotate
from .model import Component, Layout, Pad, Polygon, StackLayer, Track, Via

UNIT = 2.54e-9          # one internal unit = 1/10000 mil
MIL = 25.4e-6
_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_END = 0xFFFFFFFE
_FREE = 0xFFFFFFFF


# ------------------------------------------------------------------ OLE2 / CFB
class CompoundFile:
    """Minimal read-only OLE2 compound file (enough for Altium documents)."""

    def __init__(self, data):
        if data[:8] != _MAGIC:
            raise ValueError("not an OLE2 compound file")
        self.data = data
        self.ssz = 1 << struct.unpack_from("<H", data, 0x1E)[0]
        self.msz = 1 << struct.unpack_from("<H", data, 0x20)[0]
        (n_fat, dir_start, _, self.cutoff, mini_start, n_mini,
         difat_start, n_difat) = struct.unpack_from("<IIIIIIII", data, 0x2C)
        difat = list(struct.unpack_from("<109I", data, 0x4C))
        sec, guard = difat_start, 0
        per = self.ssz // 4
        while sec not in (_END, _FREE) and guard < 100000:
            block = struct.unpack_from(f"<{per}I", data, self._off(sec))
            difat.extend(block[:-1])
            sec = block[-1]
            guard += 1
        fat = []
        for s in difat:
            if s in (_END, _FREE):
                continue
            fat.extend(struct.unpack_from(f"<{per}I", data, self._off(s)))
        self.fat = fat
        self.minifat = []
        if mini_start not in (_END, _FREE):
            raw = self._chain(mini_start)
            self.minifat = list(struct.unpack_from(f"<{len(raw) // 4}I", raw))
        self._entries = []
        raw = self._chain(dir_start)
        for k in range(len(raw) // 128):
            e = raw[k * 128:(k + 1) * 128]
            nlen = struct.unpack_from("<H", e, 0x40)[0]
            name = e[:max(nlen - 2, 0)].decode("utf-16-le", "replace")
            typ = e[0x42]
            left, right, child = struct.unpack_from("<III", e, 0x44)
            start = struct.unpack_from("<I", e, 0x74)[0]
            size = struct.unpack_from("<Q", e, 0x78)[0]
            if self.ssz == 512:
                size &= 0xFFFFFFFF
            self._entries.append((name, typ, left, right, child, start, size))
        self.streams = {}
        if self._entries:
            root = self._entries[0]
            self._mini = self._chain(root[5])[:root[6]] if root[5] not in (_END, _FREE) else b""
            self._walk(root[4], ())

    def _off(self, sector):
        return (sector + 1) * self.ssz

    def _chain(self, start):
        out, sec, seen = [], start, 0
        while sec not in (_END, _FREE) and sec < len(self.fat) and seen <= len(self.fat):
            o = self._off(sec)
            out.append(self.data[o:o + self.ssz])
            sec = self.fat[sec]
            seen += 1
        return b"".join(out)

    def _mini_chain(self, start):
        out, sec, seen = [], start, 0
        while sec not in (_END, _FREE) and sec < len(self.minifat) and seen <= len(self.minifat):
            out.append(self._mini[sec * self.msz:(sec + 1) * self.msz])
            sec = self.minifat[sec]
            seen += 1
        return b"".join(out)

    def _walk(self, idx, path, depth=0):
        if idx == _FREE or idx >= len(self._entries) or depth > 10000:
            return
        name, typ, left, right, child, start, size = self._entries[idx]
        self._walk(left, path, depth + 1)
        here = path + (name.lower(),)
        if typ == 2:
            self.streams[here] = (start, size)
        elif typ == 1:
            self._walk(child, here, depth + 1)
        self._walk(right, path, depth + 1)

    def read(self, *path):
        key = tuple(p.lower() for p in path)
        if key not in self.streams:
            return None
        start, size = self.streams[key]
        raw = self._mini_chain(start) if size < self.cutoff else self._chain(start)
        return raw[:size]


# ------------------------------------------------------------------- helpers
def _props(raw):
    """``|KEY=VALUE|...`` -> dict with upper-case keys."""
    text = raw.split(b"\x00", 1)[0].decode("latin-1")
    out = {}
    for item in text.split("|"):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip().upper()] = v.strip()
    for k in [k for k in out if k.startswith("%UTF8%")]:
        out[k[6:]] = out[k].encode("latin-1").decode("utf-8", "replace")
    return out


def _text_records(data):
    pos = 0
    while pos + 4 <= len(data):
        n = struct.unpack_from("<I", data, pos)[0] & 0x00FFFFFF
        yield _props(data[pos + 4:pos + 4 + n])
        pos += 4 + n


def _len(v, default=0.0):
    if v is None or v == "":
        return default
    v = v.strip().lower().lstrip("+")
    try:
        if v.endswith("mil"):
            return float(v[:-3]) * MIL
        if v.endswith("mm"):
            return float(v[:-2]) * 1e-3
        return float(v) * MIL
    except ValueError:
        return default


def _true(v):
    return str(v).upper() in ("T", "TRUE")


def _subrecords(data):
    """Yield (type, [payloads]) for a binary primitive stream."""
    counts = {1: 1, 4: 1, 6: 1, 3: 1, 11: 1, 2: 6, 5: 2, 12: 1}
    pos, n = 0, len(data)
    while pos < n:
        typ = data[pos]
        pos += 1
        subs = []
        for _ in range(counts.get(typ, 1)):
            if pos + 4 > n:
                return
            ln = struct.unpack_from("<I", data, pos)[0]
            subs.append(data[pos + 4:pos + 4 + ln])
            pos += 4 + ln
        yield typ, subs


_NAMED = {"TOP": 1, "BOTTOM": 32, "MULTILAYER": 74, "KEEPOUT": 56}


def _layer_id(name):
    """Layer id of an ASCII layer name (TOP, MID3, PLANE2, BOTTOM...)."""
    if name is None:
        return 0
    n = name.upper().replace(" ", "")
    if n in _NAMED:
        return _NAMED[n]
    for prefix, base in (("MID", 1), ("PLANE", 38), ("INTERNALPLANE", 38), ("MIDLAYER", 1)):
        if n.startswith(prefix) and n[len(prefix):].isdigit():
            return base + int(n[len(prefix):])
    return int(n) if n.isdigit() else 0


class _Builder:
    """Shared between the binary and the ASCII reader."""

    def __init__(self, name):
        self.lay = Layout(name)
        self.lay.source = "Altium"
        self.nets = []
        self.comps = []          # Component objects by index
        self.layer_name = {}     # layer id -> copper layer name
        self.plane_net = {}
        self.outline_pts = None
        self.poured = False
        self.on_plane = 0
        self.odd_pads = 0

    # ---- board record: outline + stack
    def board(self, p):
        if "LAYER1NAME" in p and not self.layer_name:
            n, guard, order = 1, 0, []
            while n and n not in order and guard < 100:
                order.append(n)
                try:
                    n = int(p.get(f"LAYER{n}NEXT", "0") or 0)
                except ValueError:
                    n = 0
                guard += 1
            if 32 not in order:
                order.append(32)
            for k, n in enumerate(order):
                name = p.get(f"LAYER{n}NAME") or f"Layer{n}"
                self.layer_name[n] = name
                self.lay.stackup.append(StackLayer(name, "copper",
                                                   _len(p.get(f"LAYER{n}COPTHICK"), 35.56e-6) or 35.56e-6))
                if k < len(order) - 1:
                    try:
                        er = float(p.get(f"LAYER{n}DIELCONST", "4.8") or 4.8)
                    except ValueError:
                        er = 4.8
                    self.lay.stackup.append(StackLayer(
                        f"dielectric {k + 1}", "dielectric",
                        _len(p.get(f"LAYER{n}DIELHEIGHT"), 0.32e-3) or 0.32e-3, er, 0.02,
                        p.get(f"LAYER{n}DIELMATERIAL", "")))
                pn = p.get(f"PLANE{n - 38}NETNAME", "") if 39 <= n <= 54 else ""
                if pn.startswith("("):                    # "(Multiple Nets)", "(No Net)"
                    self.lay.warnings.append(f"plane layer {name} is {pn.strip('()').lower()}: its copper "
                                             "was not imported, export IPC-2581 or ODB++ for split planes")
                elif pn:
                    self.plane_net[n] = pn
        pts = self._vertices(p)
        if pts is not None and self.outline_pts is None:
            self.outline_pts = pts

    @staticmethod
    def _vertices(p):
        pts, n = [], 0
        while f"VX{n}" in p:
            x, y = _len(p[f"VX{n}"]), _len(p.get(f"VY{n}"))
            kind = p.get(f"KIND{n}", "0")
            pts.append((x, y))
            if kind not in ("0", "") and f"CX{n}" in p:   # the arc leaves this vertex for the next one
                cx, cy, r = _len(p[f"CX{n}"]), _len(p.get(f"CY{n}")), _len(p.get(f"R{n}"))
                try:
                    sa, ea = float(p.get(f"SA{n}", 0)), float(p.get(f"EA{n}", 0))
                except ValueError:
                    sa = ea = 0.0
                arc = arc_center_points(cx, cy, r, sa, ea)
                arc = [tuple(a) for a in arc]
                if np.hypot(arc[0][0] - x, arc[0][1] - y) > np.hypot(arc[-1][0] - x, arc[-1][1] - y):
                    arc = arc[::-1]
                pts.extend(arc[1:-1])
            n += 1
        return np.array(pts) if len(pts) >= 3 else None

    def copper(self, lid):
        """Copper layer names of a layer id ([] if it is not copper)."""
        if lid == 74:
            return list(self.layer_name.values())
        if 39 <= lid <= 54:                               # drawn on a plane layer: removes copper
            self.on_plane += 1
            return []
        nm = self.layer_name.get(lid)
        return [nm] if nm else []

    def net(self, idx):
        return self.nets[idx] if 0 <= idx < len(self.nets) else ""

    def component(self, p):
        side = "bottom" if p.get("LAYER", "TOP").upper().startswith("BOT") else "top"
        try:
            rot = float(p.get("ROTATION", "0").replace(",", ".") or 0)
        except ValueError:
            rot = 0.0
        ref = p.get("SOURCEDESIGNATOR") or p.get("DESIGNATOR") or f"C?{len(self.comps)}"
        c = Component(ref, p.get("COMMENT", ""), p.get("PATTERN", ""), _len(p.get("X")), _len(p.get("Y")),
                      rot, side)
        self.comps.append(c)

    # ---- primitives (SI units already)
    def track(self, lid, net, x0, y0, x1, y1, w):
        for nm in self.copper(lid):
            self.lay.tracks.append(Track(nm, self.net(net), x0, y0, x1, y1, w))

    def arc(self, lid, net, cx, cy, r, sa, ea, w):
        pts = arc_center_points(cx, cy, r, sa, ea)
        for nm in self.copper(lid):
            for a, b in zip(pts[:-1], pts[1:]):
                self.lay.tracks.append(Track(nm, self.net(net), a[0], a[1], b[0], b[1], w))

    def fill(self, lid, net, x0, y0, x1, y1, rot):
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        hx, hy = 0.5 * abs(x1 - x0), 0.5 * abs(y1 - y0)
        rx, ry = rotate(np.array([-hx, hx, hx, -hx]), np.array([-hy, -hy, hy, hy]), rot)
        for nm in self.copper(lid):
            self.lay.polygons.append(Polygon(nm, self.net(net), np.column_stack([cx + rx, cy + ry])))

    def region(self, lid, net, pts, holes):
        for nm in self.copper(lid):
            self.lay.polygons.append(Polygon(nm, self.net(net), pts, holes))

    def via(self, net, x, y, dia, hole, l0, l1):
        a, b = self.layer_name.get(l0), self.layer_name.get(l1)
        names = self.lay.copper_layers or list(self.layer_name.values()) or ["Top Layer", "Bottom Layer"]
        self.lay.vias.append(Via(self.net(net), x, y, dia, hole, (a or names[0], b or names[-1])))

    def pad(self, name, lid, net, comp, x, y, w, h, shape, hole, rot):
        layers = self.copper(lid)
        if not layers:
            return
        ref = self.comps[comp].ref if 0 <= comp < len(self.comps) else ""
        if shape == 1:
            sh = "circle" if abs(w - h) < 1e-9 else "oval"
        else:
            sh = "rect"
        p = Pad(self.net(net), layers, x, y, sh, w, h, rot, hole, ref, name)
        self.lay.pads.append(p)
        if ref:
            self.comps[comp].pads.append(p)

    def finish(self):
        lay = self.lay
        if self.on_plane:
            lay.warnings.append(f"{self.on_plane} primitive(s) drawn on plane layers (split lines, "
                                "pull-backs) were left out: planes are imported solid")
        if self.odd_pads:
            lay.warnings.append(f"{self.odd_pads} pad(s) have another size or shape on inner or bottom "
                                "layers; the top one is used on every layer")
        if not lay.stackup:
            used = sorted({1, 32} | {l for l in self.layer_name})
            lay.default_stackup([self.layer_name.get(l, f"Layer{l}") for l in used])
        if self.outline_pts is not None:
            lay.outline = [self.outline_pts]
        for lid, net in self.plane_net.items():
            if self.outline_pts is not None and lid in self.layer_name:
                lay.polygons.append(Polygon(self.layer_name[lid], net, self.outline_pts))
                lay.warnings.append(f"plane layer {self.layer_name[lid]} imported as solid copper on "
                                    f"net {net}; clearances and splits are not modelled")
        for c in self.comps:
            if c.pads:
                xs, ys = [p.x for p in c.pads], [p.y for p in c.pads]
                r = max(max(p.w, p.h) for p in c.pads) / 2
                c.bbox = (min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r)
            if c.ref in lay.components:
                lay.warnings.append(f"duplicate designator {c.ref}")
            lay.components[c.ref] = c
        return lay


# -------------------------------------------------------------------- binary
def _read_binary(data, name):
    cf = CompoundFile(data)
    b = _Builder(name)

    def stream(storage):
        return cf.read(storage, "Data") or b""

    for p in _text_records(stream("Board6")):
        b.board(p)
    if not b.layer_name:
        b.layer_name = {1: "Top Layer", 32: "Bottom Layer"}
    b.nets = [p.get("NAME", "") for p in _text_records(stream("Nets6"))]
    for p in _text_records(stream("Components6")):
        b.component(p)

    i32 = lambda d, o: struct.unpack_from("<i", d, o)[0] * UNIT
    u16 = lambda d, o: struct.unpack_from("<H", d, o)[0]
    f64 = lambda d, o: struct.unpack_from("<d", d, o)[0]
    keepout = lambda d: d[2] == 2

    for typ, (d,) in _subrecords(stream("Tracks6")):
        if typ == 4 and len(d) >= 33 and not keepout(d):
            b.poured |= u16(d, 5) != 0xFFFF               # hatched pours are tracks and arcs
            b.track(d[0], u16(d, 3), i32(d, 13), i32(d, 17), i32(d, 21), i32(d, 25), i32(d, 29))
    for typ, (d,) in _subrecords(stream("Arcs6")):
        if typ == 1 and len(d) >= 45 and not keepout(d):
            b.poured |= u16(d, 5) != 0xFFFF
            b.arc(d[0], u16(d, 3), i32(d, 13), i32(d, 17), i32(d, 21), f64(d, 25), f64(d, 33), i32(d, 41))
    for typ, (d,) in _subrecords(stream("Fills6")):
        if typ == 6 and len(d) >= 37 and not keepout(d):
            b.fill(d[0], u16(d, 3), i32(d, 13), i32(d, 17), i32(d, 21), i32(d, 25), f64(d, 29))
    for typ, (d,) in _subrecords(stream("Vias6")):
        if typ == 3 and len(d) >= 31:
            b.via(u16(d, 3), i32(d, 13), i32(d, 17), i32(d, 21), i32(d, 25), d[29], d[30])
    for typ, subs in _subrecords(stream("Pads6")):
        if typ != 2 or len(subs) < 5 or len(subs[4]) < 61:
            continue
        nm = subs[0][1:1 + subs[0][0]].decode("latin-1") if subs[0] else ""
        d = subs[4]
        comp = u16(d, 7)
        if d[0] == 74 and (d[13 + 8:13 + 16] != d[13 + 24:13 + 32] or d[49] != d[51]):
            b.odd_pads += 1
        b.pad(nm, d[0], u16(d, 3), comp if comp != 0xFFFF else -1, i32(d, 13), i32(d, 17),
              i32(d, 21), i32(d, 25), d[49], i32(d, 45), f64(d, 52))
    bad_regions = 0
    # copper poured by a polygon carries no net of its own: it has the index of its polygon, which has the net
    pour_net = []
    for q in _text_records(stream("Polygons6")):
        try:
            pour_net.append(int(q.get("NET", "")))
        except ValueError:
            pour_net.append(0xFFFF)
    for typ, (d,) in _subrecords(stream("Regions6")):
        if typ != 11 or len(d) < 26:
            continue
        n_holes = u16(d, 14)
        plen = struct.unpack_from("<I", d, 18)[0]
        props = _props(d[22:22 + plen])
        pos = 22 + plen
        if pos + 4 > len(d):
            bad_regions += 1
            continue
        n = struct.unpack_from("<I", d, pos)[0]
        pos += 4
        if pos + 16 * n > len(d):
            bad_regions += 1
            continue
        pts = np.frombuffer(d, dtype="<f8", count=2 * n, offset=pos).reshape(-1, 2) * UNIT
        pos += 16 * n
        holes = []
        for _ in range(n_holes):
            if pos + 4 > len(d):
                break
            m = struct.unpack_from("<I", d, pos)[0]
            pos += 4
            if pos + 16 * m > len(d):
                break
            holes.append(np.frombuffer(d, dtype="<f8", count=2 * m, offset=pos).reshape(-1, 2) * UNIT)
            pos += 16 * m
        if _true(props.get("ISBOARDCUTOUT", "F")):
            b.lay.outline.append(pts.copy())
            continue
        if props.get("KIND", "0") != "0" or keepout(d) or len(pts) < 3:
            continue
        net_i, pour = u16(d, 3), u16(d, 5)
        if pour != 0xFFFF:
            b.poured = True
            if net_i == 0xFFFF and pour < len(pour_net):
                net_i = pour_net[pour]
        b.region(d[0], net_i, pts.copy(), [h.copy() for h in holes if len(h) >= 3])

    lay = b.finish()
    if bad_regions:
        lay.warnings.append(f"{bad_regions} region record(s) are cut short and were skipped")
    cutouts = [o for o in lay.outline[1:]] if b.outline_pts is not None else []
    if b.outline_pts is not None:
        lay.outline = [b.outline_pts] + cutouts
    n_pours = len(pour_net)
    if n_pours and not b.poured:
        lay.warnings.append(f"{n_pours} polygon pour(s) have no poured copper in the file: "
                            "repour all polygons in Altium and save again")
    return lay


# --------------------------------------------------------------------- ASCII
def _read_ascii(text, name):
    b = _Builder(name)
    recs = []
    for line in text.splitlines():
        line = line.strip()
        if "RECORD=" not in line.upper():
            continue
        recs.append(_props(line.encode("latin-1", "replace")))
    for p in recs:
        if p.get("RECORD", "").upper() == "BOARD":
            b.board(p)
    if not b.layer_name:
        b.layer_name = {1: "Top Layer", 32: "Bottom Layer"}
    for p in recs:
        kind = p.get("RECORD", "").upper()
        if kind == "NET":
            b.nets.append(p.get("NAME", ""))
        elif kind == "COMPONENT":
            b.component(p)

    def idx(p, key):
        try:
            return int(p.get(key, "-1"))
        except ValueError:
            return -1

    def ang(p, key):
        try:
            return float(p.get(key, "0").replace(",", ".") or 0)
        except ValueError:
            return 0.0

    for p in recs:
        kind = p.get("RECORD", "").upper()
        lid = _layer_id(p.get("LAYER"))
        net = idx(p, "NET")
        if _true(p.get("KEEPOUT", "F")):
            continue
        if kind == "TRACK":
            b.track(lid, net, _len(p.get("X1")), _len(p.get("Y1")), _len(p.get("X2")), _len(p.get("Y2")),
                    _len(p.get("WIDTH")))
        elif kind == "ARC":
            b.arc(lid, net, _len(p.get("LOCATION.X")), _len(p.get("LOCATION.Y")), _len(p.get("RADIUS")),
                  ang(p, "STARTANGLE"), ang(p, "ENDANGLE"), _len(p.get("WIDTH")))
        elif kind == "FILL":
            b.fill(lid, net, _len(p.get("X1")), _len(p.get("Y1")), _len(p.get("X2")), _len(p.get("Y2")),
                   ang(p, "ROTATION"))
        elif kind == "VIA":
            b.via(net, _len(p.get("X")), _len(p.get("Y")), _len(p.get("DIAMETER")), _len(p.get("HOLESIZE")),
                  _layer_id(p.get("STARTLAYER", "TOP")), _layer_id(p.get("ENDLAYER", "BOTTOM")))
        elif kind == "PAD":
            shape = {"ROUND": 1, "RECTANGLE": 2, "OCTAGONAL": 3}.get(p.get("SHAPE", "ROUND").upper(), 2)
            b.pad(p.get("NAME", ""), lid, net, idx(p, "COMPONENT"), _len(p.get("X")), _len(p.get("Y")),
                  _len(p.get("XSIZE")), _len(p.get("YSIZE")), shape, _len(p.get("HOLESIZE")),
                  ang(p, "ROTATION"))
        elif kind == "REGION":
            pts = b._vertices(p)
            if pts is not None and p.get("KIND", "0") == "0":
                b.region(lid, net, pts, [])
    lay = b.finish()
    if any(p.get("RECORD", "").upper() == "POLYGON" for p in recs) and \
            not any(p.get("RECORD", "").upper() == "REGION" for p in recs):
        lay.warnings.append("polygon pours are stored as outlines only in ASCII files; their copper "
                            "is missing. Use the binary .PcbDoc or IPC-2581 for poured boards")
    return lay


def read_altium(path):
    """Read an Altium ``.PcbDoc`` (binary or ASCII) into a Layout."""
    with open(path, "rb") as fh:
        data = fh.read()
    name = os.path.splitext(os.path.basename(path))[0]
    if data[:8] == _MAGIC:
        try:
            lay = _read_binary(data, name)
        except (struct.error, IndexError) as e:
            raise ValueError(f"{path} is cut short or damaged ({e})") from None
    elif b"RECORD=" in data[:4096].upper():
        lay = _read_ascii(data.decode("latin-1"), name)
    else:
        raise ValueError(f"{path} is neither a binary nor an ASCII Altium PCB file")
    if lay.outline:
        lay.outline = chain_loops([np.vstack([o, o[:1]]) for o in lay.outline], tol=1e-9) or lay.outline
    if not (lay.tracks or lay.polygons or lay.pads):
        lay.warnings.append("no copper was found in the file")
    return lay
