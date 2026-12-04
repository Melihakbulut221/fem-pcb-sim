"""Gerber X2 fabrication data with Excellon drill files.

A set of Gerber files is a picture of each layer; what makes it a board again
are the X2 attributes most CAD tools write today: the layer of each file
(``TF.FileFunction``), and on every object its net (``TO.N``) and, on pads,
the part and pin (``TO.P``).  Files without net attributes are refused, since
nothing could be analysed by net.

Read: a folder, a ``.zip`` of it, a ``.gbrjob`` job file, or any one Gerber
file of the set (its folder is then read).  The stackup comes from the job
file when there is one.  Clear-polarity objects, step-and-repeat and block
apertures are left out with a warning.
"""
from __future__ import annotations

import io
import json
import os
import re
import zipfile

import numpy as np

from .model import Component, Layout, Pad, Polygon, StackLayer, Track, Via

_GERBER_EXT = re.compile(r"\.(gbr|ger|pho|art|gtl|gbl|gm\d+|gko|g\d+|gp\d+|gtp|gbp|gts|gbs|gto|gbo|in\d+)$", re.I)


# ----------------------------------------------------------------- container
class _Files:
    def __init__(self, path):
        self.items = {}                                    # name -> text
        self.only = None
        if os.path.isdir(path):
            self._dir(path)
        elif zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                for n in z.namelist():
                    if not n.endswith("/") and z.getinfo(n).file_size < 200e6:
                        self._add(os.path.basename(n), z.read(n))
        else:
            if path.lower().endswith(".gbrjob"):
                with open(path, "rb") as fh:
                    job = json.loads(fh.read().decode("utf-8", "replace"))
                self.only = {q.get("Path") for q in job.get("FilesAttributes", [])} | {os.path.basename(path)}
            self._dir(os.path.dirname(os.path.abspath(path)))

    def _dir(self, d):
        for n in sorted(os.listdir(d)):
            p = os.path.join(d, n)
            if os.path.isfile(p) and os.path.getsize(p) < 200e6:
                with open(p, "rb") as fh:
                    head = fh.read(4096)
                if b"%FS" in head or head.lstrip().startswith(b"M48") or n.lower().endswith(".gbrjob"):
                    with open(p, "rb") as fh:
                        self._add(n, fh.read())

    def _add(self, name, data):
        head = data[:4096]
        if b"%FS" in head or head.lstrip().startswith(b"M48") or name.lower().endswith(".gbrjob"):
            try:
                self.items[name] = data.decode("utf-8")
            except UnicodeDecodeError:
                self.items[name] = data.decode("latin-1")

    def gerbers(self):
        return {n: t for n, t in self.items.items() if "%FS" in t[:4096]
                and (self.only is None or n in self.only)}

    def drills(self):
        return {n: t for n, t in self.items.items() if t.lstrip().startswith("M48")}

    def job(self):
        for n, t in self.items.items():
            if n.lower().endswith(".gbrjob"):
                try:
                    return json.loads(t)
                except ValueError:
                    return None
        return None


def is_gerber_set(path):
    """True when ``path`` (folder or zip) holds Gerber files rather than an ODB++ job."""
    try:
        if os.path.isdir(path):
            if os.path.exists(os.path.join(path, "matrix", "matrix")):
                return False
            return any(_GERBER_EXT.search(n) or n.lower().endswith(".gbrjob") for n in os.listdir(path))
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
            if any(n.lower().endswith("matrix/matrix") for n in names):
                return False
            return any(_GERBER_EXT.search(n) or n.lower().endswith(".gbrjob") for n in names)
    except OSError:
        pass
    return False


# ------------------------------------------------------------ aperture macros
def _expr(text, var):
    """Arithmetic of an aperture macro: numbers, $n, + - x /, brackets."""
    toks = re.findall(r"\$\d+|\d+\.?\d*|\.\d+|[-+xX/()]", text)
    pos = 0

    def atom():
        nonlocal pos
        if pos >= len(toks):
            return 0.0
        t = toks[pos]
        pos += 1
        if t == "(":
            v = add()
            pos += 1
            return v
        if t == "-":
            return -atom()
        if t == "+":
            return atom()
        if t[0] == "$":
            return float(var.get(int(t[1:]), 0.0))
        return float(t)

    def mul():
        nonlocal pos
        v = atom()
        while pos < len(toks) and toks[pos] in "xX/":
            op = toks[pos]
            pos += 1
            r = atom()
            v = v * r if op in "xX" else (v / r if r else 0.0)
        return v

    def add():
        nonlocal pos
        v = mul()
        while pos < len(toks) and toks[pos] in "+-":
            op = toks[pos]
            pos += 1
            r = mul()
            v = v + r if op == "+" else v - r
        return v
    return add()


def _rot(pts, deg):
    if not deg:
        return pts
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return pts @ np.array([[c, s], [-s, c]])


def _circle(cx, cy, d, n=16):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + 0.5 * d * np.cos(a), cy + 0.5 * d * np.sin(a)])


def _macro_points(body, params):
    """Points of all exposed primitives of a macro (file units)."""
    var = {k + 1: v for k, v in enumerate(params)}
    out = []
    for line in body:
        line = line.strip()
        if not line or line.startswith("0 ") or line == "0":
            continue
        m = re.match(r"^\$(\d+)=(.*)$", line)
        if m:
            var[int(m.group(1))] = _expr(m.group(2), var)
            continue
        v = [_expr(q, var) for q in line.split(",")]
        code = int(v[0])
        if len(v) > 1 and v[1] == 0 and code not in (6, 7):    # exposure off: a hole in the shape
            continue
        if code == 1 and len(v) >= 5:
            out.append(_rot(_circle(v[3], v[4], v[2]), v[5] if len(v) > 5 else 0.0))
        elif code == 4 and len(v) >= 5:
            n = int(v[2])
            xy = np.array(v[3:3 + 2 * (n + 1)]).reshape(-1, 2)
            out.append(_rot(xy, v[3 + 2 * (n + 1)] if len(v) > 3 + 2 * (n + 1) else 0.0))
        elif code == 5 and len(v) >= 6:
            out.append(_rot(_circle(v[3], v[4], v[5], int(v[2])), v[6] if len(v) > 6 else 0.0))
        elif code in (2, 20) and len(v) >= 7:
            w, a, b = v[2], np.array(v[3:5]), np.array(v[5:7])
            d = b - a
            ln = np.hypot(*d) or 1.0
            nrm = np.array([-d[1], d[0]]) / ln * 0.5 * w
            out.append(_rot(np.array([a + nrm, b + nrm, b - nrm, a - nrm]), v[7] if len(v) > 7 else 0.0))
        elif code == 21 and len(v) >= 6:
            w, h, cx, cy = v[2:6]
            box = np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2],
                            [cx - w / 2, cy + h / 2]])
            out.append(_rot(box, v[6] if len(v) > 6 else 0.0))
        elif code == 22 and len(v) >= 6:                    # line by its lower left corner
            w, h, x0, y0 = v[2:6]
            box = np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]])
            out.append(_rot(box, v[6] if len(v) > 6 else 0.0))
        elif code in (6, 7) and len(v) >= 4:
            out.append(_circle(v[1], v[2], v[3]))
    return np.vstack(out) if out else np.zeros((0, 2))


def _hull(pts):
    if len(pts) < 3:
        return pts
    try:
        from scipy.spatial import ConvexHull
        return pts[ConvexHull(pts).vertices]
    except Exception:                                       # degenerate (all on a line)
        lo, hi = pts.min(0), pts.max(0)
        return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])


# ------------------------------------------------------------------- one file
class _Gerber:
    def __init__(self, name, text):
        self.name = name
        self.attrs = {}                 # file attributes
        self.tracks = []                # (net, x0, y0, x1, y1, width)
        self.polys = []                 # (net, points)
        self.flashes = []               # (net, x, y, aperture, ref, pin, function)
        self.apertures = {}             # code -> dict(shape, w, h, points, function)
        self.skipped = {"clear": 0, "repeat": 0, "block": 0}
        self.has_nets = False
        self._parse(text)

    @property
    def function(self):
        return self.attrs.get(".FileFunction", [])

    def _parse(self, text):
        unit, dec, whole, trailing = 1e-3, 6, 4, False
        macros, ap_attr, obj = {}, {}, {}
        cur = None
        x = y = 0.0
        mode, region, dark, quadrant = 1, False, True, True
        contour = []
        in_block = False
        last_op = None
        num = re.compile(r"([XYIJ])([-+]?\d+)")
        dcode = re.compile(r"D0*(\d+)$")
        self.zero_flashes = 0

        def text_of(q):
            """Attribute text with its \\uXXXX escapes undone."""
            return re.sub(r"\\u([0-9A-Fa-f]{4})", lambda m: chr(int(m.group(1), 16)), q)

        def coord(v):
            if trailing:                                    # trailing zeros left out: pad on the right
                neg = v.startswith("-")
                digits = v.lstrip("+-").ljust(whole + dec, "0")
                return (-1 if neg else 1) * int(digits) / 10 ** dec * unit
            return int(v) / 10 ** dec * unit

        def close():
            if len(contour) >= 3 and dark and not in_block:
                pts = np.array(contour)
                if np.allclose(pts[0], pts[-1]):
                    pts = pts[:-1]
                if len(pts) >= 3:
                    self.polys.append((obj.get("N", ""), pts))
            elif len(contour) >= 3:
                self.skipped["clear" if not dark else "block"] += 1
            contour.clear()

        def arc(x0, y0, x1, y1, i, j, cw):
            if quadrant:
                cx, cy = x0 + i, y0 + j
            else:                                           # single quadrant: the signs of I and J are not given
                if x0 == x1 and y0 == y1:
                    return [(x1, y1)]                       # no arc at all in this mode
                best = None
                for si in (1, -1):
                    for sj in (1, -1):
                        c = (x0 + si * abs(i), y0 + sj * abs(j))
                        err = abs(np.hypot(x0 - c[0], y0 - c[1]) - np.hypot(x1 - c[0], y1 - c[1]))
                        b0, b1 = np.arctan2(y0 - c[1], x0 - c[0]), np.arctan2(y1 - c[1], x1 - c[0])
                        sweep = (b0 - b1) % (2 * np.pi) if cw else (b1 - b0) % (2 * np.pi)
                        key = (round(err / max(unit * 1e-3, 1e-12)) > 2, sweep > np.pi / 2 + 1e-6, err)
                        if best is None or key < best[0]:
                            best = (key, c)
                cx, cy = best[1]
            r = np.hypot(x0 - cx, y0 - cy)
            a0, a1 = np.arctan2(y0 - cy, x0 - cx), np.arctan2(y1 - cy, x1 - cx)
            if cw:
                if a1 >= a0 - 1e-12:
                    a1 -= 2 * np.pi
            elif a1 <= a0 + 1e-12:
                a1 += 2 * np.pi
            n = max(2, int(np.ceil(abs(a1 - a0) / np.radians(10.0))))
            a = np.linspace(a0, a1, n + 1)[1:]
            pts = [(cx + r * np.cos(q), cy + r * np.sin(q)) for q in a]
            pts[-1] = (x1, y1)
            return pts

        # comments may hold anything, a % included; they start a command, never sit inside one
        text = re.sub(r"(?:^|(?<=[*%\n\r]))[ \t]*G0*4(?!\d)[^*]*\*", "", text)
        for ext, cmd in re.findall(r"%([^%]*)%|([^%*]*)\*", text):
            if ext:
                parts = [q.strip() for q in ext.replace("\n", "").replace("\r", "").split("*") if q.strip()]
                if not parts:
                    continue
                if parts[0].startswith("AM"):                 # a macro: the rest of the block is its body
                    macros[parts[0][2:]] = [q.strip() for q in ext.split("*")[1:]]
                    continue
                for head in parts:
                    if head.startswith("FS"):
                        m = re.search(r"X(\d)(\d)", head)
                        if m:
                            whole, dec = int(m.group(1)), int(m.group(2))
                        trailing = head[2:3] == "T"
                    elif head.startswith("MO"):
                        unit = 25.4e-3 if head[2:4] == "IN" else 1e-3
                    elif head.startswith("AD"):
                        m = re.match(r"ADD0*(\d+)([^,]+),?(.*)$", head)
                        if not m:
                            continue
                        code, tpl, par = int(m.group(1)), m.group(2), m.group(3)
                        p = [float(q) for q in re.split(r"[xX]", par) if q.strip()] if par else []
                        ap = {"function": (ap_attr.get(".AperFunction") or [""])[0], "points": None}
                        if tpl == "C" and p:
                            ap.update(shape="circle", w=p[0] * unit, h=p[0] * unit)
                        elif tpl == "R" and len(p) >= 2:
                            ap.update(shape="rect", w=p[0] * unit, h=p[1] * unit)
                        elif tpl == "O" and len(p) >= 2:
                            ap.update(shape="oval", w=p[0] * unit, h=p[1] * unit)
                        elif tpl == "P" and p:
                            ap.update(shape="circle", w=p[0] * unit, h=p[0] * unit)
                        elif tpl in macros:
                            pts = _hull(_macro_points(macros[tpl], p)) * unit
                            if len(pts) >= 3:
                                lo, hi = pts.min(0), pts.max(0)
                                ap.update(shape="polygon", w=float(hi[0] - lo[0]), h=float(hi[1] - lo[1]), points=pts)
                            else:
                                ap.update(shape="circle", w=0.0, h=0.0)
                        else:
                            ap.update(shape="circle", w=0.0, h=0.0)
                        self.apertures[code] = ap
                    elif head.startswith("TF"):
                        q = text_of(head[2:]).split(",")
                        self.attrs[q[0]] = q[1:]
                    elif head.startswith("TA"):
                        q = text_of(head[2:]).split(",")
                        ap_attr[q[0]] = q[1:]
                    elif head.startswith("TO"):
                        q = head[2:].split(",")
                        key = q[0].lstrip(".")
                        if key == "N":
                            net = text_of(",".join(q[1:]))
                            obj["N"] = "" if net in ("N/C", "") else net
                            self.has_nets = True
                        elif key == "P":
                            obj["P"] = (text_of(q[1]) if len(q) > 1 else "", text_of(q[2]) if len(q) > 2 else "")
                        elif key == "C":
                            obj["C"] = text_of(q[1]) if len(q) > 1 else ""
                    elif head.startswith("TD"):
                        key = head[2:].lstrip(".")
                        if not key:
                            ap_attr.clear()
                            obj.clear()
                        else:
                            ap_attr.pop("." + key, None)
                            obj.pop(key, None)
                    elif head.startswith("LP"):
                        dark = head[2:3] != "C"
                    elif head.startswith("SR"):
                        if re.search(r"X0*([2-9]|\d\d+)|Y0*([2-9]|\d\d+)", head):
                            self.skipped["repeat"] += 1
                    elif head.startswith("AB"):
                        in_block = len(head) > 2
                        if in_block:
                            self.skipped["block"] += 1
                continue
            cmd = cmd.strip().replace("\n", "").replace("\r", "")
            if not cmd:
                continue
            while True:                                      # leading G codes, possibly glued to coordinates
                m = re.match(r"G0*(\d+)", cmd)
                if not m:
                    break
                g = int(m.group(1))
                cmd = cmd[m.end():]
                if g in (1, 2, 3):
                    mode = g
                elif g == 36:
                    region = True
                    contour.clear()
                elif g == 37:
                    close()
                    region = False
                elif g == 74:
                    quadrant = False
                elif g == 75:
                    quadrant = True
                elif g == 70:
                    unit = 25.4e-3
                elif g == 71:
                    unit = 1e-3
            if not cmd or cmd.startswith("M"):
                continue
            m = dcode.search(cmd)
            d = int(m.group(1)) if m else None
            body = cmd[:m.start()] if m else cmd
            if d is not None and d >= 10 and not body:
                cur = d
                continue
            vals = {k: coord(v) for k, v in num.findall(body)}
            nx, ny = vals.get("X", x), vals.get("Y", y)
            if d is None:
                d = last_op if vals else None                # deprecated: the operation code is modal
            elif d in (1, 2, 3):
                last_op = d
            if d == 2:
                if region:
                    close()
                    contour.append((nx, ny))
            elif d == 1:
                pts = [(nx, ny)] if mode == 1 else arc(x, y, nx, ny, vals.get("I", 0.0), vals.get("J", 0.0), mode == 2)
                if region:
                    if not contour:
                        contour.append((x, y))
                    contour.extend(pts)
                elif not dark or in_block:
                    self.skipped["clear" if not dark else "block"] += 1
                else:
                    ap = self.apertures.get(cur)
                    w = min(ap["w"], ap["h"]) if ap else 0.0
                    px, py = x, y
                    for qx, qy in pts:
                        self.tracks.append((obj.get("N", ""), px, py, qx, qy, w))
                        px, py = qx, qy
            elif d == 3:
                if not dark or in_block:
                    self.skipped["clear" if not dark else "block"] += 1
                else:
                    ref, pin = obj.get("P", (obj.get("C", ""), ""))
                    self.flashes.append((obj.get("N", ""), nx, ny, cur, ref, pin))
                    if self.apertures.get(cur, {"w": 0.0})["w"] <= 0:
                        self.zero_flashes += 1
            x, y = nx, ny


def _drill_hits(text):
    """(x, y, diameter, plated) of every hit of an Excellon file."""
    unit, tools, cur, out = 1e-3, {}, None, []
    file_plated = "TF.FileFunction,NonPlated" not in text[:4000]
    tool_plated, pending = {}, None
    fmt, pad_right = None, False                           # (integer, decimal) digits; trailing zeros left out
    header = True
    x = y = 0.0

    def val(s):
        if "." in s:
            return float(s) * unit
        whole, dec = fmt or ((2, 4) if unit != 1e-3 else (3, 3))
        neg = s.startswith("-")
        digits = s.lstrip("+-")
        if pad_right:
            digits = digits.ljust(whole + dec, "0")
        return (-1 if neg else 1) * int(digits or "0") / 10 ** dec * unit

    def point(tok):
        nonlocal x, y
        got = dict(re.findall(r"([XY])([-+]?[\d.]+)", tok))
        if "X" in got:
            x = val(got["X"])
        if "Y" in got:
            y = val(got["Y"])
        return bool(got)

    def hit():
        out.append((x, y, tools.get(cur, 0.0), tool_plated.get(cur, file_plated)))
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(";"):
            m = re.search(r"FILE_FORMAT\s*=\s*(\d+)\s*:\s*(\d+)", line)
            if m:
                fmt = (int(m.group(1)), int(m.group(2)))
            if "TA.AperFunction" in line:
                pending = "NonPlated" not in line
            continue
        up = line.upper()
        if up.startswith("METRIC") or up.startswith("INCH") or up in ("M71", "M72"):
            unit = 1e-3 if up.startswith("METRIC") or up == "M71" else 25.4e-3
            if ",LZ" in up:                                 # leading zeros kept, so the trailing ones are missing
                pad_right = True
            elif ",TZ" in up:
                pad_right = False
            m = re.search(r",(0+)\.(0+)", up)
            if m:
                fmt = (len(m.group(1)), len(m.group(2)))
            continue
        m = re.match(r"^T0*(\d+).*?C([\d.]+)", up)
        if m:                                               # a tool definition
            tools[int(m.group(1))] = float(m.group(2)) * unit
            if pending is not None:
                tool_plated[int(m.group(1))] = pending
                pending = None
            continue
        if up in ("%", "M95"):
            header = False
            continue
        m = re.match(r"^T0*(\d+)", up)
        if m:                                               # a tool selection, possibly with feed and speed
            cur = int(m.group(1))
            continue
        if header and not re.match(r"^[XYR]", up):
            continue
        if re.match(r"^(G0?[0-3](?!\d)|M1[5-7])", up):      # routing moves are not holes
            point(re.sub(r"^G0?[0-3]", "", up))
            continue
        if cur is None:
            continue
        m = re.match(r"^R(\d+)(.*)$", up)
        if m:                                               # repeat the last hole with an offset
            step = dict(re.findall(r"([XY])([-+]?[\d.]+)", m.group(2)))
            dx, dy = val(step.get("X", "0.0")), val(step.get("Y", "0.0"))
            for _ in range(int(m.group(1))):
                x, y = x + dx, y + dy
                hit()
            continue
        if "G85" in up:                                     # a slot: both of its ends
            a, b = up.split("G85", 1)
            if point(a):
                hit()
            if point(b):
                hit()
            continue
        if point(up):
            hit()
    return out


def _chain(segs, tol=2e-6):
    """Closed loops from loose line segments."""
    key = lambda p: (round(p[0] / tol), round(p[1] / tol))              # noqa: E731
    ends = {}
    for k, (a, b) in enumerate(segs):
        ends.setdefault(key(a), []).append((k, 0))
        ends.setdefault(key(b), []).append((k, 1))
    used, loops = set(), []
    for k0 in range(len(segs)):
        if k0 in used:
            continue
        used.add(k0)
        pts = [segs[k0][0], segs[k0][1]]
        while True:
            nxt = [(k, e) for k, e in ends.get(key(pts[-1]), []) if k not in used]
            if not nxt:
                break
            k, e = nxt[0]
            used.add(k)
            pts.append(segs[k][1 - e])
        if len(pts) >= 4 and key(pts[0]) == key(pts[-1]):
            loops.append(np.array(pts[:-1]))
    return loops


# ------------------------------------------------------------------ the board
def read_gerber(path):
    """Read a set of Gerber X2 files (folder, zip, job file or one of the files)."""
    files = _Files(path)
    gerbers = {n: _Gerber(n, t) for n, t in files.gerbers().items()}
    if not gerbers:
        raise ValueError(f"no Gerber files found in {path}")
    job = files.job()
    lay = Layout(os.path.splitext(os.path.basename(os.path.normpath(path)))[0])
    lay.source = "gerber"

    copper = []
    for g in gerbers.values():
        f = g.function
        if f and f[0] == "Copper" and len(f) > 1:
            m = re.match(r"L(\d+)", f[1])
            if m:
                copper.append((int(m.group(1)), g))
    if not copper:
        raise ValueError("none of the Gerber files says which copper layer it is (TF.FileFunction): "
                         "export Gerber X2 with attributes")
    copper.sort(key=lambda q: q[0])
    if not any(g.has_nets for _, g in copper):
        raise ValueError("the Gerber files carry no net attributes (TO.N), so nothing can be analysed by net: "
                         "export them as Gerber X2 with netlist attributes, or use ODB++ or IPC-2581")
    n = len(copper)
    names = ["F.Cu" if k == 0 else "B.Cu" if k == n - 1 else f"In{k}.Cu" for k in range(n)] if n > 1 else ["F.Cu"]

    # ---- stackup
    stack = [q for q in (job or {}).get("MaterialStackup", []) if q.get("Type") in ("Copper", "Dielectric")]
    if sum(q["Type"] == "Copper" for q in stack) == n and all(q.get("Thickness") for q in stack):
        k = 0
        for q in stack:
            if q["Type"] == "Copper":
                lay.stackup.append(StackLayer(names[k], "copper", float(q["Thickness"]) * 1e-3))
                k += 1
            else:
                lay.stackup.append(StackLayer(q.get("Name", "dielectric"), "dielectric", float(q["Thickness"]) * 1e-3,
                                              float(q.get("DielectricConstant") or 4.3),
                                              float(q.get("LossTangent") or 0.02), q.get("Material", "")))
        if not any(q.get("DielectricConstant") for q in stack if q["Type"] == "Dielectric"):
            lay.warnings.append("the job file gives no permittivity: 4.3 is assumed")
    else:
        thick = float((job or {}).get("GeneralSpecs", {}).get("BoardThickness") or 1.6) * 1e-3
        lay.default_stackup(names, thick)

    # ---- outline
    for g in gerbers.values():
        if g.function and g.function[0] == "Profile":
            lay.outline = [p for _, p in g.polys] + _chain([((a, b), (c, d)) for _, a, b, c, d, _ in g.tracks])
    def _area(p):
        return 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))
    lay.outline.sort(key=_area, reverse=True)               # the board edge first, cut-outs after it
    # ---- drills
    hits = {}
    for t in files.drills().values():
        for x, y, d, plated in _drill_hits(t):
            if plated:
                hits[(round(x * 1e6 / 5), round(y * 1e6 / 5))] = d

    def drill_at(x, y):
        kx, ky = round(x * 1e6 / 5), round(y * 1e6 / 5)
        for dx in (0, -1, 1):
            for dy in (0, -1, 1):
                d = hits.get((kx + dx, ky + dy))
                if d:
                    return d
        return 0.0

    # ---- copper
    pads, via_pads = {}, {}
    skipped = {"clear": 0, "repeat": 0, "block": 0}
    for (_, g), layer in zip(copper, names):
        for k in skipped:
            skipped[k] += g.skipped[k]
        for net, x0, y0, x1, y1, w in g.tracks:
            if w > 0 and (x0 != x1 or y0 != y1):
                lay.tracks.append(Track(layer, net, x0, y0, x1, y1, w))
        for net, pts in g.polys:
            lay.polygons.append(Polygon(layer, net, pts))
        for net, x, y, code, ref, pin in g.flashes:
            ap = g.apertures.get(code)
            if ap is None or ap["w"] <= 0:
                continue
            pos = (round(x * 1e6), round(y * 1e6))
            is_via = ap["function"] == "ViaPad" or (not ap["function"] and not ref and ap["shape"] == "circle"
                                                    and drill_at(x, y) > 0)
            if is_via:
                v = via_pads.setdefault(pos, {"net": net, "x": x, "y": y, "size": 0.0, "layers": []})
                v["size"] = max(v["size"], ap["w"])
                v["layers"].append(layer)
                v["net"] = v["net"] or net
                continue
            key = (ref, pin, pos) if ref else ("", net, pos)
            p = pads.get(key)
            if p is None:
                pts = ap["points"] + np.array([x, y]) if ap["points"] is not None else None
                pads[key] = Pad(net, [layer], x, y, ap["shape"], ap["w"], ap["h"], 0.0, drill_at(x, y), ref, pin, pts)
            elif layer not in p.layers:
                p.layers.append(layer)
    lay.pads = list(pads.values())
    for v in via_pads.values():
        ls = sorted(set(v["layers"]), key=names.index)
        d = drill_at(v["x"], v["y"]) or 0.5 * v["size"]
        if len(ls) == 1:                                    # pads on the other layers were left out of the plot
            ls = [names[0], names[-1]] if n > 1 else ls * 2
        lay.vias.append(Via(v["net"], v["x"], v["y"], v["size"], d, (ls[0], ls[-1])))

    # ---- parts, from the pads that name them
    for p in lay.pads:
        if not p.ref:
            continue
        c = lay.components.get(p.ref)
        if c is None:
            c = lay.components[p.ref] = Component(p.ref)
            c.side = "top"
        c.pads.append(p)
    for c in lay.components.values():
        x0 = min(p.x - p.w / 2 for p in c.pads)
        x1 = max(p.x + p.w / 2 for p in c.pads)
        y0 = min(p.y - p.h / 2 for p in c.pads)
        y1 = max(p.y + p.h / 2 for p in c.pads)
        c.bbox = (x0, y0, x1, y1)
        c.x, c.y = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if all(names[0] not in p.layers for p in c.pads):
            c.side = "bottom"

    if not lay.outline:
        xs = [q for t in lay.tracks for q in (t.x0, t.x1)] + [p.x for p in lay.pads]
        ys = [q for t in lay.tracks for q in (t.y0, t.y1)] + [p.y for p in lay.pads]
        for p in lay.polygons:
            xs += [p.points[:, 0].min(), p.points[:, 0].max()]
            ys += [p.points[:, 1].min(), p.points[:, 1].max()]
        if xs:
            m = 1e-3
            lay.outline = [np.array([[min(xs) - m, min(ys) - m], [max(xs) + m, min(ys) - m],
                                     [max(xs) + m, max(ys) + m], [min(xs) - m, max(ys) + m]])]
        lay.warnings.append("no board profile file (TF.FileFunction,Profile): the outline is the box around the copper")
    if not hits:
        lay.warnings.append("no drill file: via and pad holes are guessed from the pad sizes")
    elif via_pads and sum(drill_at(v["x"], v["y"]) > 0 for v in via_pads.values()) < 0.5 * len(via_pads):
        lay.warnings.append("the drill file does not line up with the via pads (another origin or number format?): "
                            "holes without a hit are guessed from the pad sizes")
    lost = sum(g.zero_flashes for _, g in copper)
    if lost:
        lay.warnings.append(f"{lost} flashes use an aperture whose shape could not be read and are left out")
    if skipped["clear"]:
        lay.warnings.append(f"{skipped['clear']} clear-polarity objects are left out: copper they cut away is "
                            "still counted")
    if skipped["repeat"] or skipped["block"]:
        lay.warnings.append("step-and-repeat or block apertures are not read: a panel must be exported as one board")
    lay.warnings.append("parts are rebuilt from the pin attributes of the pads: their outline is the box around "
                        "their pads, values and footprints are not in Gerber files")
    return lay
