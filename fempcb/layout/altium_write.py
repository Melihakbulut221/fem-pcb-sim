"""Altium writers (ASCII and binary ``.PcbDoc``).

These exist mainly so the Altium reader can be tested without proprietary
sample files: a board is written and read back.  The files carry copper,
nets, components, the outline and the layer stack, which is what an analysis
needs; they are not complete Altium documents.
"""
from __future__ import annotations

import struct

import numpy as np

from .altium import MIL, UNIT, _MAGIC

_END, _FREE, _FATSECT = 0xFFFFFFFE, 0xFFFFFFFF, 0xFFFFFFFD


def _layer_ids(layout):
    names = layout.copper_layers
    ids = {names[0]: 1}
    for k, nm in enumerate(names[1:-1], start=2):
        ids[nm] = k
    if len(names) > 1:
        ids[names[-1]] = 32
    return ids


def _mil(v):
    return f"{v / MIL:.4f}mil"


def _board_props(layout, ids):
    p = {"RECORD": "Board"}
    names = layout.copper_layers
    stack = [l for l in layout.stackup if l.kind != "mask"]
    for k, nm in enumerate(names):
        n = ids[nm]
        p[f"LAYER{n}NAME"] = nm
        p[f"LAYER{n}PREV"] = ids[names[k - 1]] if k else 0
        p[f"LAYER{n}NEXT"] = ids[names[k + 1]] if k < len(names) - 1 else 0
        p[f"LAYER{n}COPTHICK"] = _mil(layout.layer(nm).thickness)
        i = stack.index(layout.layer(nm))
        diel = []
        for l in stack[i + 1:]:
            if l.kind == "copper":
                break
            diel.append(l)
        if diel:
            p[f"LAYER{n}DIELHEIGHT"] = _mil(sum(l.thickness for l in diel))
            p[f"LAYER{n}DIELCONST"] = f"{diel[0].eps_r:g}"
    loop = layout.outline[0] if layout.outline else None
    if loop is None:
        x0, y0, x1, y1 = layout.bbox
        loop = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    for k, (x, y) in enumerate(loop):
        p[f"VX{k}"], p[f"VY{k}"], p[f"KIND{k}"] = _mil(x), _mil(y), 0
    return p


def _line(p):
    return "|" + "|".join(f"{k}={v}" for k, v in p.items())


def _indices(layout):
    nets = {n: k for k, n in enumerate(layout.nets)}
    comps = {r: k for k, r in enumerate(layout.components)}
    return nets, comps


def _pad_layer(pad, ids):
    return 74 if len(pad.layers) > 1 else ids[pad.layers[0]]


_ASCII_NAME = {1: "TOP", 32: "BOTTOM", 74: "MULTILAYER"}


def write_altium_ascii(layout, path):
    """Write a Layout as an Altium ASCII PCB file."""
    ids = _layer_ids(layout)
    lname = lambda n: _ASCII_NAME.get(n, f"MID{n - 1}")
    nets, comps = _indices(layout)
    out = [_line(_board_props(layout, ids))]
    out += [_line({"RECORD": "Net", "NAME": n}) for n in nets]
    for c in layout.components.values():
        out.append(_line({"RECORD": "Component", "LAYER": "BOTTOM" if c.side == "bottom" else "TOP",
                          "X": _mil(c.x), "Y": _mil(c.y), "ROTATION": f"{c.rot:g}",
                          "PATTERN": c.footprint, "SOURCEDESIGNATOR": c.ref, "COMMENT": c.value}))
    for t in layout.tracks:
        out.append(_line({"RECORD": "Track", "LAYER": lname(ids[t.layer]), "NET": nets.get(t.net, -1),
                          "X1": _mil(t.x0), "Y1": _mil(t.y0), "X2": _mil(t.x1), "Y2": _mil(t.y1),
                          "WIDTH": _mil(t.width)}))
    for v in layout.vias:
        out.append(_line({"RECORD": "Via", "NET": nets.get(v.net, -1), "X": _mil(v.x), "Y": _mil(v.y),
                          "DIAMETER": _mil(v.size), "HOLESIZE": _mil(v.drill),
                          "STARTLAYER": lname(ids[v.layers[0]]), "ENDLAYER": lname(ids[v.layers[1]])}))
    for p in layout.pads:
        out.append(_line({"RECORD": "Pad", "NAME": p.number, "LAYER": lname(_pad_layer(p, ids)),
                          "NET": nets.get(p.net, -1), "COMPONENT": comps.get(p.ref, -1),
                          "X": _mil(p.x), "Y": _mil(p.y), "XSIZE": _mil(p.w), "YSIZE": _mil(p.h),
                          "SHAPE": "ROUND" if p.shape in ("circle", "oval") else "RECTANGLE",
                          "HOLESIZE": _mil(p.drill), "ROTATION": f"{p.rot:g}"}))
    for poly in layout.polygons:
        p = {"RECORD": "Region", "LAYER": lname(ids[poly.layer]), "NET": nets.get(poly.net, -1), "KIND": 0}
        for k, (x, y) in enumerate(poly.points):
            p[f"VX{k}"], p[f"VY{k}"] = _mil(x), _mil(y)
        out.append(_line(p))
    with open(path, "w", encoding="latin-1", errors="replace", newline="\r\n") as fh:
        fh.write("\n".join(out) + "\n")


# ----------------------------------------------------------------- binary
def _text_rec(p):
    body = _line(p).encode("latin-1", "replace") + b"\x00"
    return struct.pack("<I", len(body)) + body


def _sub(payload):
    return struct.pack("<I", len(payload)) + payload


def _iu(v):
    return int(round(v / UNIT))


def _header(layer, net, comp=0xFFFF, poly=0xFFFF):
    return struct.pack("<BBBHHH", layer, 0x04, 0, net, poly, comp) + b"\x00" * 4


def _streams(layout, as_pours=False):
    ids = _layer_ids(layout)
    nets, comps = _indices(layout)
    ni = lambda n: nets.get(n, 0xFFFF)
    s = {"Board6": _text_rec(_board_props(layout, ids)),
         "Nets6": b"".join(_text_rec({"NAME": n}) for n in nets),
         "Components6": b"".join(
             _text_rec({"LAYER": "BOTTOM" if c.side == "bottom" else "TOP", "X": _mil(c.x), "Y": _mil(c.y),
                        "ROTATION": f"{c.rot:g}", "PATTERN": c.footprint, "SOURCEDESIGNATOR": c.ref,
                        "COMMENT": c.value}) for c in layout.components.values())}
    tr = []
    for t in layout.tracks:
        d = _header(ids[t.layer], ni(t.net)) + struct.pack("<iiiii", _iu(t.x0), _iu(t.y0), _iu(t.x1),
                                                           _iu(t.y1), _iu(t.width)) + b"\x00" * 13
        tr.append(b"\x04" + _sub(d))
    s["Tracks6"] = b"".join(tr)
    vs = []
    for v in layout.vias:
        d = _header(74, ni(v.net)) + struct.pack("<iiiiBB", _iu(v.x), _iu(v.y), _iu(v.size), _iu(v.drill),
                                                 ids[v.layers[0]], ids[v.layers[1]]) + b"\x00" * 10
        vs.append(b"\x03" + _sub(d))
    s["Vias6"] = b"".join(vs)
    ps = []
    for p in layout.pads:
        nm = p.number.encode("latin-1", "replace")[:255]
        shape = 1 if p.shape in ("circle", "oval") else 2
        d = _header(_pad_layer(p, ids), ni(p.net), comps.get(p.ref, 0xFFFF))
        d += struct.pack("<ii", _iu(p.x), _iu(p.y))
        d += struct.pack("<iiiiii", _iu(p.w), _iu(p.h), _iu(p.w), _iu(p.h), _iu(p.w), _iu(p.h))
        d += struct.pack("<iBBBd", _iu(p.drill), shape, shape, shape, p.rot)
        d += struct.pack("<B", 1 if p.drill > 0 else 0) + b"\x00" * (110 - len(d) - 1)
        ps.append(b"\x02" + _sub(bytes([len(nm)]) + nm) + _sub(b"") + _sub(b"") + _sub(b"") + _sub(d) + _sub(b""))
    s["Pads6"] = b"".join(ps)
    rs, pours = [], []
    for k, poly in enumerate(layout.polygons):
        props = _line({"V7_LAYER": "", "KIND": 0, "ISBOARDCUTOUT": "FALSE"}).encode("latin-1") + b"\x00"
        if as_pours:     # as Altium stores poured copper: the region has no net, only the index of its polygon
            pours.append(_text_rec({"NET": ni(poly.net), "POLYGONTYPE": "Polygon", "HATCHSTYLE": "Solid"}))
            d = _header(ids[poly.layer], 0xFFFF, poly=k)[:9] + b"\x00" * 5
        else:
            d = _header(ids[poly.layer], ni(poly.net))[:9] + b"\x00" * 5
        d += struct.pack("<H", len(poly.holes)) + b"\x00" * 2
        d += struct.pack("<I", len(props)) + props
        d += struct.pack("<I", len(poly.points)) + (np.asarray(poly.points) / UNIT).astype("<f8").tobytes()
        for h in poly.holes:
            d += struct.pack("<I", len(h)) + (np.asarray(h) / UNIT).astype("<f8").tobytes()
        rs.append(b"\x0b" + _sub(d))
    s["Regions6"] = b"".join(rs)
    counts = {"Board6": 1, "Nets6": len(nets), "Components6": len(layout.components),
              "Tracks6": len(layout.tracks), "Vias6": len(layout.vias), "Pads6": len(layout.pads),
              "Regions6": len(layout.polygons)}
    if as_pours:
        s["Polygons6"] = b"".join(pours)
        counts["Polygons6"] = len(pours)
    return s, counts


def write_compound(path, storages):
    """Write an OLE2 compound file.  ``storages`` maps a storage name to a
    dict of stream name -> bytes (one level of nesting, as Altium uses)."""
    ssz, msz, cutoff = 512, 64, 4096
    # directory entries: root, then for each storage its entry followed by its streams
    entries = [["Root Entry", 5, _FREE, _FREE, _FREE, None]]
    top = []
    for sname, streams in storages.items():
        sid = len(entries)
        top.append(sid)
        entries.append([sname, 1, _FREE, _FREE, _FREE, None])
        kids = []
        for name, data in streams.items():
            kids.append(len(entries))
            entries.append([name, 2, _FREE, _FREE, _FREE, data])
        for a, b in zip(kids[:-1], kids[1:]):     # degenerate tree: a right-leaning chain
            entries[a][3] = b
        entries[sid][4] = kids[0] if kids else _FREE
    for a, b in zip(top[:-1], top[1:]):
        entries[a][3] = b
    entries[0][4] = top[0] if top else _FREE

    mini, minifat, big = bytearray(), [], []     # big: list of (entry index, data)
    start, size = {}, {}
    for k, e in enumerate(entries):
        data = e[5]
        if e[1] != 2:
            continue
        size[k] = len(data)
        if len(data) == 0:
            start[k] = _END
        elif len(data) < cutoff:
            first = len(mini) // msz
            n = -(-len(data) // msz)
            minifat.extend(list(range(first + 1, first + n)) + [_END])
            mini.extend(data + b"\x00" * (n * msz - len(data)))
            start[k] = first
        else:
            big.append((k, data))

    sectors, fat = [], []

    def add_chain(data):
        n = max(1, -(-len(data) // ssz))
        first = len(sectors)
        for i in range(n):
            sectors.append(data[i * ssz:(i + 1) * ssz].ljust(ssz, b"\x00"))
            fat.append(first + i + 1 if i < n - 1 else _END)
        return first

    for k, data in big:
        start[k] = add_chain(data)
    mini_start = add_chain(bytes(mini)) if mini else _END
    minifat_start = add_chain(struct.pack(f"<{len(minifat)}I", *minifat)) if minifat else _END
    n_minifat = -(-len(minifat) * 4 // ssz) if minifat else 0

    dir_bytes = bytearray()
    for k, (name, typ, left, right, child, data) in enumerate(entries):
        raw = (name + "\x00").encode("utf-16-le")
        e = bytearray(128)
        e[:len(raw)] = raw
        struct.pack_into("<H", e, 0x40, len(raw))
        e[0x42] = typ
        e[0x43] = 1
        struct.pack_into("<III", e, 0x44, left, right, child)
        if typ == 5:
            struct.pack_into("<I", e, 0x74, mini_start)
            struct.pack_into("<Q", e, 0x78, len(mini))
        elif typ == 2:
            struct.pack_into("<I", e, 0x74, start[k])
            struct.pack_into("<Q", e, 0x78, size[k])
        dir_bytes += e
    while len(dir_bytes) % ssz:
        e = bytearray(128)
        struct.pack_into("<III", e, 0x44, _FREE, _FREE, _FREE)
        dir_bytes += e
    dir_start = add_chain(bytes(dir_bytes))

    per = ssz // 4
    n_fat = 1
    while n_fat * per < len(fat) + n_fat:
        n_fat += 1
    if n_fat > 109:
        raise ValueError("file too large for this simple writer")
    fat_first = len(sectors)
    fat = fat + [_FATSECT] * n_fat
    fat += [_FREE] * (n_fat * per - len(fat))
    for i in range(n_fat):
        sectors.append(struct.pack(f"<{per}I", *fat[i * per:(i + 1) * per]))

    head = bytearray(512)
    head[:8] = _MAGIC
    struct.pack_into("<HHHHH", head, 0x18, 0x3E, 3, 0xFFFE, 9, 6)
    struct.pack_into("<IIIIIIII", head, 0x2C, n_fat, dir_start, 0, cutoff, minifat_start, n_minifat, _END, 0)
    difat = [fat_first + i for i in range(n_fat)] + [_FREE] * (109 - n_fat)
    struct.pack_into("<109I", head, 0x4C, *difat)
    with open(path, "wb") as fh:
        fh.write(bytes(head))
        for s in sectors:
            fh.write(s)


def write_altium_binary(layout, path, as_pours=False):
    """Write a Layout as a binary Altium ``.PcbDoc``.  With ``as_pours`` the
    polygons are written the way Altium Designer stores poured copper."""
    streams, counts = _streams(layout, as_pours)
    storages = {"FileHeader": {}}
    for name, data in streams.items():
        storages[name] = {"Header": struct.pack("<I", counts[name]), "Data": data}
    storages["FileHeader"] = {"Data": b"\x00" * 16}
    write_compound(path, storages)
