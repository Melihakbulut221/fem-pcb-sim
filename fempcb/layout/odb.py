"""ODB++ reader (a job as a directory, ``.zip``, ``.tgz`` or ``.tar``).

What is read: the layer matrix (copper and dielectric layers in order, drill
spans), the layer attributes for thicknesses and material constants, the
copper features of the first step (lines, arcs, pads with standard symbols,
surfaces with holes), the net of every feature from ``eda/data``, the
components with their pins, and the board profile.  Negative features, text
and user-defined symbols are counted in a warning and left out or replaced
by their bounding circle.
"""
from __future__ import annotations

import io
import os
import re
import tarfile
import zipfile

import numpy as np

from .model import Component, Layout, Pad, Polygon, StackLayer, Track, Via

_COPPER = ("SIGNAL", "POWER_GROUND", "MIXED")
_NUM = r"([0-9]*\.?[0-9]+)"
_SYM = [
    (re.compile(rf"^r{_NUM}$"), lambda m: ("circle", m[0], m[0], 0.0)),
    (re.compile(rf"^s{_NUM}$"), lambda m: ("rect", m[0], m[0], 0.0)),
    (re.compile(rf"^rect{_NUM}x{_NUM}$"), lambda m: ("rect", m[0], m[1], 0.0)),
    (re.compile(rf"^rect{_NUM}x{_NUM}x[rc]{_NUM}(?:x[1-4]+)?$"), lambda m: ("roundrect", m[0], m[1], m[2])),
    (re.compile(rf"^oval{_NUM}x{_NUM}$"), lambda m: ("oval", m[0], m[1], 0.0)),
    (re.compile(rf"^di{_NUM}x{_NUM}$"), lambda m: ("rect", 0.7 * m[0], 0.7 * m[1], 0.0)),
    (re.compile(rf"^oct{_NUM}x{_NUM}x{_NUM}$"), lambda m: ("roundrect", m[0], m[1], m[2])),
    (re.compile(rf"^donut_r{_NUM}x{_NUM}$"), lambda m: ("circle", m[0], m[0], 0.0)),
    (re.compile(rf"^donut_s{_NUM}x{_NUM}$"), lambda m: ("rect", m[0], m[0], 0.0)),
    (re.compile(rf"^el{_NUM}x{_NUM}$"), lambda m: ("oval", m[0], m[1], 0.0)),
]


def _unlzw(data):
    """Decompress a UNIX ``compress`` (.Z) stream, the way old ODB++ jobs
    store large feature files."""
    if len(data) < 3 or data[0] != 0x1F or data[1] != 0x9D:
        raise ValueError("not a .Z file")
    max_bits, block = data[2] & 0x1F, bool(data[2] & 0x80)
    if not 9 <= max_bits <= 16:
        raise ValueError("unsupported .Z file")
    table = [bytes([i]) for i in range(256)] + ([b""] if block else [])
    out = bytearray()
    bits, pos, n = 9, 3 * 8, len(data) * 8
    start = pos                               # codes are padded to groups of eight when the width changes
    prev = None

    def align():
        nonlocal pos, start
        used = pos - start
        pos += (-used) % (8 * bits)
        start = pos
    while pos + bits <= n:
        byte, shift = divmod(pos, 8)
        code = (int.from_bytes(data[byte:byte + 4], "little") >> shift) & ((1 << bits) - 1)
        pos += bits
        if block and code == 256:
            align()
            del table[257:]
            bits, prev = 9, None
            start = pos
            continue
        if prev is None:
            entry = table[code]
        elif code < len(table):
            entry = table[code]
            if len(table) < (1 << max_bits):
                table.append(prev + entry[:1])
        elif code == len(table):
            entry = prev + prev[:1]
            if len(table) < (1 << max_bits):
                table.append(entry)
        else:
            raise ValueError("corrupt .Z file")
        out += entry
        prev = entry
        if len(table) >= (1 << bits) and bits < max_bits:
            align()
            bits += 1
            start = pos
    return bytes(out)


class _Job:
    """The files of a job by lower-case path relative to the job root."""

    def __init__(self, path):
        self.files = {}
        if os.path.isdir(path):
            for root, _, names in os.walk(path):
                for n in names:
                    full = os.path.join(root, n)
                    self.files[os.path.relpath(full, path).replace(os.sep, "/").lower()] = full
            self._read = lambda ref: open(ref, "rb").read()
        elif zipfile.is_zipfile(path):
            zf = zipfile.ZipFile(path)
            self.files = {i.filename.replace("\\", "/").lower(): i for i in zf.infolist() if not i.is_dir()}
            self._read = zf.read
        elif tarfile.is_tarfile(path):
            tf = tarfile.open(path)
            self.files = {m.name.lower(): m for m in tf.getmembers() if m.isfile()}
            self._read = lambda ref: tf.extractfile(ref).read()
        else:
            raise ValueError(f"{path}: not an ODB++ directory, .zip or .tgz")
        roots = [k[:-len("matrix/matrix")] for k in self.files if k.endswith("matrix/matrix")]
        if not roots:
            raise ValueError(f"{path}: no matrix/matrix file, this is not an ODB++ job")
        self.root = min(roots, key=len)

    def has(self, rel):
        return self.root + rel.lower() in self.files

    def text(self, rel):
        key = self.root + rel.lower()
        for suffix in ("", ".z", ".gz"):
            if key + suffix in self.files:
                data = self._read(self.files[key + suffix])
                if data[:2] == b"\x1f\x8b":
                    import gzip
                    data = gzip.decompress(data)
                elif data[:2] == b"\x1f\x9d":
                    data = _unlzw(data)
                return data.decode("utf-8", "replace")
        return None

    def under(self, rel):
        pre = self.root + rel.lower()
        return sorted(k[len(self.root):] for k in self.files if k.startswith(pre))


def _blocks(text):
    """``NAME { key=value ... }`` blocks of a matrix or tools file."""
    out = []
    for m in re.finditer(r"(\w+)\s*\{(.*?)\}", text, re.S):
        d = {}
        for line in m.group(2).splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                d[k.strip().upper()] = v.strip()
        out.append((m.group(1).upper(), d))
    return out


def _attrs(text):
    d = {}
    for line in (text or "").splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            d[k.strip().lower()] = v.strip()
    return d


def _scale(text, default):
    m = re.search(r"^\s*(?:UNITS|U)\s*=?\s*(\w+)", text or "", re.M)
    if m:
        return 25.4e-3 if m.group(1).upper().startswith("I") else 1e-3
    return default


def _arc(xs, ys, xe, ye, xc, yc, cw, step=np.radians(6.0)):
    """Points along an arc (excluding the start, including the end)."""
    a0, a1 = np.arctan2(ys - yc, xs - xc), np.arctan2(ye - yc, xe - xc)
    r = 0.5 * (np.hypot(xs - xc, ys - yc) + np.hypot(xe - xc, ye - yc))
    if cw:
        if a1 >= a0:
            a1 -= 2 * np.pi
    elif a1 <= a0:
        a1 += 2 * np.pi
    n = max(2, int(np.ceil(abs(a1 - a0) / step)))
    a = np.linspace(a0, a1, n + 1)[1:]
    pts = np.column_stack([xc + r * np.cos(a), yc + r * np.sin(a)])
    pts[-1] = (xe, ye)
    return pts


class _Features:
    """One features file: symbols and the records, numbered as the net list
    refers to them."""

    def __init__(self, text, unit):
        self.unit = _scale(text, unit)
        sym_unit = 1e-6 if self.unit == 1e-3 else 25.4e-6          # microns or mils
        self.symbols = {}
        self.records = []           # (kind, data) per feature
        self.negative = self.skipped = 0
        self.user = None            # name -> (w, h) of a symbol drawn in the job's symbols folder
        lines = text.splitlines()
        k = 0
        while k < len(lines):
            line = lines[k].strip()
            k += 1
            if not line or line[0] in "#@&":
                continue
            if line[0] == "$":
                parts = line.split()
                su = sym_unit
                if len(parts) > 2:                              # per-symbol unit: I = mils, M = microns
                    su = 25.4e-6 if parts[2].upper().startswith("I") else 1e-6
                self.symbols[int(parts[0][1:])] = (parts[1], su)
                continue
            body = line.split(";")[0].split()
            tag = body[0]
            if tag == "L":
                x0, y0, x1, y1 = (float(v) * self.unit for v in body[1:5])
                self._add("L", (x0, y0, x1, y1, int(body[5])), body[6])
            elif tag == "A":
                v = [float(q) * self.unit for q in body[1:7]]
                self._add("A", (*v, int(body[7]), body[10].upper() == "Y"), body[8])
            elif tag == "P":
                x, y = float(body[1]) * self.unit, float(body[2]) * self.unit
                if body[3] == "-1":                             # resized symbol: -1 <symbol> <factor>
                    del body[3], body[4]
                orient = int(body[6]) if len(body) > 6 else 0
                if orient >= 8:
                    rot, mirror = float(body[7]), orient == 9
                else:
                    rot, mirror = 90.0 * (orient % 4), orient >= 4
                self._add("P", (x, y, int(body[3]), rot, mirror), body[4])
            elif tag == "S":
                islands = []
                while k < len(lines):
                    q = lines[k].split()
                    k += 1
                    if not q:
                        continue
                    if q[0] == "SE":
                        break
                    if q[0] == "OB":
                        pts = [(float(q[1]) * self.unit, float(q[2]) * self.unit)]
                        hole = q[3].upper() == "H" if len(q) > 3 else False
                    elif q[0] == "OS":
                        pts.append((float(q[1]) * self.unit, float(q[2]) * self.unit))
                    elif q[0] == "OC":
                        xe, ye, xc, yc = (float(v) * self.unit for v in q[1:5])
                        pts.extend(map(tuple, _arc(pts[-1][0], pts[-1][1], xe, ye, xc, yc, q[5].upper() == "Y")))
                    elif q[0] == "OE":
                        arr = np.array([p for i, p in enumerate(pts) if i == 0 or p != pts[i - 1]])
                        if len(arr) > 1 and tuple(arr[0]) == tuple(arr[-1]):
                            arr = arr[:-1]
                        if len(arr) >= 3:
                            if hole and islands:
                                islands[-1][1].append(arr)
                            elif not hole:
                                islands.append((arr, []))
                self._add("S", islands, body[1] if len(body) > 1 else "P")
            elif tag in ("T", "B"):
                self.records.append(("skip", None))
                self.skipped += 1
            # anything else (UNITS=, F n, ID=...) is not a feature

    def _add(self, kind, data, polarity):
        if polarity.upper() == "N":
            self.negative += 1
            self.records.append(("skip", None))
        else:
            self.records.append((kind, data))

    def bbox(self):
        """(w, h) of everything drawn here, for a user symbol; None if empty."""
        lo, hi = [], []
        for kind, d in self.records:
            if kind == "P":
                _, w, h, _ = self.shape(d[2], set())
                lo.append((d[0] - w / 2, d[1] - h / 2)); hi.append((d[0] + w / 2, d[1] + h / 2))
            elif kind in ("L", "A"):
                w = self.shape(d[-1] if kind == "L" else d[6], set())[1]
                xs, ys = (d[0], d[2]), (d[1], d[3])
                lo.append((min(xs) - w / 2, min(ys) - w / 2)); hi.append((max(xs) + w / 2, max(ys) + w / 2))
            elif kind == "S":
                for o, _ in d:
                    lo.append(tuple(o.min(0))); hi.append(tuple(o.max(0)))
        if not lo:
            return None
        lo, hi = np.min(lo, 0), np.max(hi, 0)
        return (2 * float(max(abs(lo[0]), abs(hi[0]))), 2 * float(max(abs(lo[1]), abs(hi[1]))))

    def shape(self, index, unknown):
        """(shape, w, h, corner radius) of a symbol in metres."""
        name, su = self.symbols.get(index, ("r0", 1e-6))
        for rx, fn in _SYM:
            m = rx.match(name)
            if m:
                kind, w, h, r = fn([float(v) for v in m.groups()])
                return kind, w * su, h * su, r * su
        box = self.user(name) if self.user else None
        if box:
            return "rect", box[0], box[1], 0.0
        unknown.add(name)
        nums = [float(v) for v in re.findall(_NUM, name)]
        size = max(nums[:2]) * su if nums else 0.5e-3
        return "circle", size, size, 0.0


def _inside(points, poly):
    """Even-odd test of points (n, 2) against one closed outline."""
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    x0, y0 = poly[:, 0][None, :], poly[:, 1][None, :]
    x1, y1 = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return cross.sum(1) % 2 == 1


def _adopt_nets(lay):
    """Give a pour that carries no net in the job the net of the pads and
    vias that sit on it (some exporters leave drawn copper shapes out of the
    net list)."""
    loose = [p for p in lay.polygons if not p.net]
    if not loose:
        return
    copper = lay.copper_layers
    marks = {}
    for pad in lay.pads:
        if pad.net:
            for l in pad.layers:
                marks.setdefault(l, []).append((pad.x, pad.y, pad.net))
    for v in lay.vias:
        if v.net:
            for l in lay.layers_between(*v.layers):
                marks.setdefault(l, []).append((v.x, v.y, v.net))
    adopted = 0
    for p in loose:
        m = marks.get(p.layer)
        if not m:
            continue
        xy = np.array([(q[0], q[1]) for q in m])
        lo, hi = p.points.min(0), p.points.max(0)
        near = np.flatnonzero(np.all((xy >= lo) & (xy <= hi), axis=1))
        if not len(near):
            continue
        hit = near[_inside(xy[near], p.points)]
        nets = {m[k][2] for k in hit}
        if len(nets) == 1:
            p.net = nets.pop()
            adopted += 1
    lay.warnings.append(f"{len(loose)} copper shapes carry no net in the job; {adopted} of them were given the net "
                        "of the pads and vias that sit on them")


def read_odb(path):
    """Read an ODB++ job into a :class:`Layout`."""
    job = _Job(path)
    lay = Layout(os.path.splitext(os.path.basename(os.path.normpath(path)))[0])
    lay.source = "odb++"
    unit = _scale(job.text("misc/info"), 25.4e-3)             # the default unit of ODB++ is the inch

    steps, rows = [], []
    for kind, d in _blocks(job.text("matrix/matrix")):
        if kind == "STEP":
            steps.append(d.get("NAME", "").lower())
        elif kind == "LAYER" and d.get("CONTEXT", "BOARD").upper() == "BOARD":
            rows.append((int(d.get("ROW", len(rows))), d))
    if not steps:
        raise ValueError("the ODB++ job has no step")
    step = next((s for s in steps if s in ("pcb", "cad", "board", "edit", "brd")), None) or \
        next((s for s in steps if not any(w in s for w in ("panel", "pnl", "array", "coupon"))), steps[0])
    if len(steps) > 1:
        lay.warnings.append(f"{len(steps)} steps in the job, read {step}")
    base = f"steps/{step}/"
    rows.sort(key=lambda q: q[0])

    # ---- stackup
    kicad = "kicad" in (job.text("misc/info") or "").lower()

    def pretty(n):
        """KiCad's own layer names back from the upper case of the matrix."""
        m = re.match(r"^(F|B|IN\d+)\.CU$", n) if kicad else None
        return f"{m.group(1).capitalize()}.Cu" if m else n
    copper, drills, unknown, negative_layers = [], [], set(), []
    folder = {}                       # layer name -> name of its folder in the job
    for _, d in rows:
        raw, kind = d.get("NAME", ""), d.get("TYPE", "").upper()
        name = pretty(raw)
        folder[name] = raw
        a = _attrs(job.text(f"{base}layers/{raw}/attrlist"))
        a_unit = _scale(job.text(f"{base}layers/{raw}/attrlist"), unit)
        thick = float(a[".layer_dielectric"]) * a_unit if a.get(".layer_dielectric") else None
        if kind in _COPPER:
            if a.get(".copper_weight"):
                w = float(a[".copper_weight"])
                if w > 10:                                 # KiCad writes microns here, and they are exact
                    thick = w * 1e-6
                elif thick is None and w > 0:              # the rule is ounces per square foot
                    thick = w * 34.8e-6
            lay.stackup.append(StackLayer(name, "copper", thick or 35e-6))
            copper.append(name)
            if d.get("POLARITY", "").upper().startswith("N"):
                negative_layers.append(name)
        elif kind == "DIELECTRIC":
            lay.stackup.append(StackLayer(name, "dielectric", thick or 0.0,
                                          float(a.get(".dielectric_constant") or 4.3),
                                          float(a.get(".loss_tangent") or 0.02), a.get(".material", "")))
        elif kind == "DRILL":
            drills.append((name, pretty(d.get("START_NAME", "")), pretty(d.get("END_NAME", ""))))
    if not copper:
        raise ValueError("the ODB++ matrix has no copper layer")
    # copper layers with nothing between them, or dielectrics without a thickness
    fixed, missing = [], 0
    for k, l in enumerate(lay.stackup):
        if l.kind == "copper" and fixed and fixed[-1].kind == "copper":
            fixed.append(StackLayer(f"dielectric_{k}", "dielectric", 0.0))
        fixed.append(l)
    for l in fixed:
        if l.kind == "dielectric" and l.thickness <= 0:
            missing += 1
    if missing:
        total = max(1.6e-3 - sum(l.thickness for l in fixed), 0.2e-3 * missing)
        for l in fixed:
            if l.kind == "dielectric" and l.thickness <= 0:
                l.thickness = total / missing
        lay.warnings.append(f"{missing} dielectric layers have no thickness in the job: a 1.6 mm board is assumed")
    while fixed and fixed[0].kind == "dielectric":
        fixed.pop(0)
    while fixed and fixed[-1].kind == "dielectric":
        fixed.pop()
    lay.stackup = fixed

    # ---- features of the copper and drill layers
    feats, user_boxes = {}, {}

    def user_symbol(name):
        key = name.lower()
        if key not in user_boxes:
            text = job.text(f"symbols/{key}/features")
            user_boxes[key] = _Features(text, unit).bbox() if text else None
        return user_boxes[key]

    for name in copper + [d[0] for d in drills]:
        text = job.text(f"{base}layers/{folder[name]}/features")
        feats[name.lower()] = _Features(text or "", unit)
        feats[name.lower()].user = user_symbol
    negative = sum(f.negative for f in feats.values())
    if negative:
        lay.warnings.append(f"{negative} negative (clearing) features on copper layers are left out: "
                            "copper there is overestimated")

    # ---- nets: which feature belongs to which net, toeprints and vias
    net_of = {}                       # (layer, feature index) -> net
    toeprints, via_groups = [], []    # (net, side, component index, pin index, fids), (net, fids)
    packages = []
    eda = job.text(f"{base}eda/data") or ""
    eda_unit = _scale(eda, unit)
    lyr, net, group = [], "", None
    for line in eda.splitlines():
        if not line or line[0] == "#":
            continue
        tag = line[:4].strip()
        if tag == "LYR":
            lyr = [n.lower() for n in line.split()[1:]]
        elif tag == "NET":
            net = line[4:].split(";")[0].strip()
            net = "" if net.upper() in ("$NONE$", "$NONE") else net
            group = None
        elif tag == "SNT":
            q = line.split()
            group = []
            if len(q) > 4 and q[1] == "TOP":
                toeprints.append((net, q[2].upper(), int(q[3]), int(q[4]), group))
            elif len(q) > 1 and q[1] == "VIA":
                via_groups.append((net, group))
        elif tag == "FID":
            q = line.split()
            if len(q) >= 4 and int(q[2]) < len(lyr):
                key = (lyr[int(q[2])], int(q[3]))
                if q[1] == "C":
                    net_of[key] = net
                if group is not None:
                    group.append((q[1], key))
        elif tag == "FGR":                                   # feature groups (text) follow the nets
            net, group = "", None
        elif tag == "PKG":
            net, group = "", None
            q = line.split(";")[0].split()
            packages.append(tuple(float(v) * eda_unit for v in q[-4:]) if len(q) >= 6 else None)
    if not net_of and not toeprints:
        lay.warnings.append("the job has no eda/data net list: every feature is without a net")

    # ---- components
    comp_at = {}                      # (side, index) -> (Component, {pin index: pin name})
    for side, folder in (("T", "comp_+_top"), ("B", "comp_+_bot")):
        text = job.text(f"{base}layers/{folder}/components")
        if not text:
            continue
        c_unit = _scale(text, unit)
        cur = None
        for line in text.splitlines():
            q = line.split(";")[0].split()
            if not q:
                continue
            if q[0] == "CMP" and len(q) >= 7:
                x, y, rot = float(q[2]) * c_unit, float(q[3]) * c_unit, float(q[4])
                comp = Component(q[6], "", q[7] if len(q) > 7 else "", x, y, -rot, "top" if side == "T" else "bottom")
                pkg = packages[int(q[1])] if q[1].isdigit() and int(q[1]) < len(packages) else None
                if pkg:
                    a = np.radians(-rot)                         # ODB++ turns clockwise
                    cs, sn = np.cos(a), np.sin(a)
                    cx = np.array([pkg[0], pkg[2], pkg[2], pkg[0]]) * (-1 if q[5].upper() == "M" else 1)
                    cy = np.array([pkg[1], pkg[1], pkg[3], pkg[3]])
                    px, py = x + cx * cs - cy * sn, y + cx * sn + cy * cs
                    comp.bbox = (float(px.min()), float(py.min()), float(px.max()), float(py.max()))
                ref = comp.ref
                while ref in lay.components:
                    ref += "_"
                comp.ref = ref
                lay.components[ref] = comp
                cur = (comp, {}, {})
                comp_at[(side, len([1 for s, _ in comp_at if s == side]))] = cur
            elif q[0] == "PRP" and cur and len(q) >= 2 and q[1].lower() == "value":
                cur[0].value = line.split("'", 1)[1].rsplit("'", 1)[0] if "'" in line else ""
            elif q[0] == "TOP" and cur and len(q) >= 9:
                cur[1][int(q[1])] = q[8]
                cur[2][int(q[1])] = (float(q[2]) * c_unit, float(q[3]) * c_unit)

    # ---- pads of component pins and vias (their features are taken out of the free list)
    used = set()
    span = {d[0].lower(): (d[1], d[2]) for d in drills}
    by_lower = {c.lower(): c for c in copper}

    def copper_name(n):
        return by_lower.get(n.lower(), n)

    def describe(fids):
        """Copper pads and the drill of a group of features of one pin or via."""
        cu, hole, hole_layer = [], 0.0, None
        for kind, (layer, idx) in fids:
            f = feats.get(layer)
            if f is None or idx >= len(f.records) or f.records[idx][0] not in ("P", "S", "L"):
                continue
            if f.records[idx][0] == "L":                   # an oblong pad drawn as one stroke
                if kind == "H" or layer not in by_lower:
                    continue
                x0, y0, x1, y1, sym = f.records[idx][1]
                w = f.shape(sym, unknown)[1]
                cu.append((by_lower[layer], 0.5 * (x0 + x1), 0.5 * (y0 + y1),
                           ("oval", float(np.hypot(x1 - x0, y1 - y0)) + w, w, 0.0),
                           -float(np.degrees(np.arctan2(y1 - y0, x1 - x0))), (layer, idx)))
                continue
            if f.records[idx][0] == "S":                   # a pad drawn as a filled outline
                if kind == "H" or layer not in by_lower or not f.records[idx][1]:
                    continue
                pts = max((o for o, _ in f.records[idx][1]), key=len)
                lo, hi = pts.min(0), pts.max(0)
                cu.append((by_lower[layer], float(0.5 * (lo[0] + hi[0])), float(0.5 * (lo[1] + hi[1])),
                           ("polygon", float(hi[0] - lo[0]), float(hi[1] - lo[1]), pts), 0.0, (layer, idx)))
                continue
            x, y, sym, rot, mirror = f.records[idx][1]
            shape = f.shape(sym, unknown)
            if kind == "H":
                hole, hole_layer = shape[1], layer
            elif layer in by_lower:
                cu.append((by_lower[layer], x, y, shape, rot, (layer, idx)))
        return cu, hole, hole_layer

    def make_pad(net, cu, hole, ref="", number=""):
        name, x, y, (shape, w, h, extra), rot, _ = cu[0]
        layers = list(dict.fromkeys(c[0] for c in cu))
        return Pad(net, layers, x, y, shape, w, h, -rot, hole, ref, number,
                   points=extra if shape == "polygon" else None)

    at_xy = {}

    def by_place(side, xy):
        """A pad feature of the outer layer at a pin position (jobs that list no FID for their pins)."""
        layer = (copper[0] if side == "T" else copper[-1]).lower()
        if layer not in at_xy:
            f = feats.get(layer)
            at_xy[layer] = {(round(d[0] * 1e6), round(d[1] * 1e6)): k for k, (kind, d) in
                            enumerate(f.records if f else []) if kind == "P"}
        k = at_xy[layer].get((round(xy[0] * 1e6), round(xy[1] * 1e6)))
        return [("C", (layer, k))] if k is not None and (layer, k) not in used else []

    for net, side, ci, pi, fids in toeprints:
        comp, pins, places = comp_at.get((side, ci), (None, {}, {}))
        if not fids and pi in places:
            fids = by_place(side, places[pi])
        cu, hole, _ = describe(fids)
        if not cu:
            continue
        outer = "top" if side == "T" else "bottom"
        cu.sort(key=lambda c: copper.index(c[0]) if outer == "top" else -copper.index(c[0]))
        pad = make_pad(net, cu, hole, comp.ref if comp else "", pins.get(pi, str(pi + 1)))
        lay.pads.append(pad)
        if comp:
            comp.pads.append(pad)
        used.update(c[5] for c in cu)
    for net, fids in via_groups:
        cu, hole, hole_layer = describe(fids)
        if not cu:
            continue
        used.update(c[5] for c in cu)
        order = sorted(cu, key=lambda c: copper.index(c[0]))
        first, last = order[0][0], order[-1][0]
        if hole_layer in span and span[hole_layer][0] and span[hole_layer][1]:
            a, b = copper_name(span[hole_layer][0]), copper_name(span[hole_layer][1])
            if a in copper and b in copper:
                first, last = sorted((a, b), key=copper.index)
        size = max(c[3][1] for c in cu)
        if hole <= 0:
            hole = 0.5 * size
        lay.vias.append(Via(net, order[0][1], order[0][2], size, hole, (first, last)))

    # ---- tracks, pours and the pads that belong to no pin
    for name in copper:
        f = feats[name.lower()]
        for idx, (kind, data) in enumerate(f.records):
            key = (name.lower(), idx)
            net = net_of.get(key, "")
            if kind == "L":
                x0, y0, x1, y1, sym = data
                w = f.shape(sym, unknown)[1]
                if (x0, y0) == (x1, y1):
                    if key not in used:
                        lay.pads.append(Pad(net, [name], x0, y0, "circle", w, w))
                else:
                    lay.tracks.append(Track(name, net, x0, y0, x1, y1, w))
            elif kind == "A":
                xs, ys, xe, ye, xc, yc, sym, cw = data
                w = f.shape(sym, unknown)[1]
                pts = np.vstack([[xs, ys], _arc(xs, ys, xe, ye, xc, yc, cw)])
                for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
                    lay.tracks.append(Track(name, net, float(xa), float(ya), float(xb), float(yb), w))
            elif kind == "S" and key not in used:
                for outline, holes in data:
                    lay.polygons.append(Polygon(name, net, outline, holes=holes))
            elif kind == "P" and key not in used:
                x, y, sym, rot, mirror = data
                shape, w, h, _ = f.shape(sym, unknown)
                lay.pads.append(Pad(net, [name], x, y, shape, w, h, -rot))
    if unknown:
        lay.warnings.append(f"{len(unknown)} symbols are not standard shapes and are drawn as circles ("
                            + ", ".join(sorted(unknown)[:5]) + (", ..." if len(unknown) > 5 else "") + ")")

    _adopt_nets(lay)

    # ---- board edge
    prof = job.text(f"{base}profile")
    if prof:
        for kind, data in _Features(prof, unit).records:
            if kind == "S":
                for outline, holes in data:
                    lay.outline.append(outline)
                    lay.outline.extend(holes)
    if negative_layers:
        # a negative plane holds its clearances, not its copper: take it as a solid plane
        edge = max(lay.outline, key=len) if lay.outline else None
        for name in negative_layers:
            lay.tracks = [t for t in lay.tracks if t.layer != name]
            lay.polygons = [p for p in lay.polygons if p.layer != name]
            if edge is not None:
                lay.polygons.append(Polygon(name, "", edge))
        lay.warnings.append(f"{len(negative_layers)} plane layers are drawn negative ({', '.join(negative_layers)}): "
                            "they are taken as solid copper without clearances and without a net")
    if not lay.stackup or not (lay.tracks or lay.polygons or lay.pads):
        raise ValueError("the ODB++ job has no copper features")
    return lay
