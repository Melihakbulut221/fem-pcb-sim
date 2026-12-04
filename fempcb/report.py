"""Reports of a project run: one self-contained HTML page, JSON for scripts
and JUnit XML for CI systems."""
from __future__ import annotations

import base64
import datetime
import html
import json
import os
from xml.sax.saxutils import escape, quoteattr

import numpy as np

_CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1c2430;--mute:#5f6b7a;--line:#dfe3e8;--ok:#1a7f4b;--bad:#c62828;
--warn:#b26a00;--info:#44607c}
@media (prefers-color-scheme:dark){:root{--bg:#14181d;--card:#1c2229;--ink:#e6eaef;--mute:#9aa6b2;
--line:#2c343d;--ok:#4cc38a;--bad:#ff6b6b;--warn:#f0a84a;--info:#8fb1d1}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:34px 0 10px}h3{font-size:15px;margin:18px 0 6px}
.sub{color:var(--mute);margin-bottom:18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:12px 0}
.verdict{display:flex;gap:18px;align-items:center;flex-wrap:wrap}
.big{font-size:22px;font-weight:700;padding:6px 16px;border-radius:8px;color:#fff}
.big.pass{background:var(--ok)}.big.fail{background:var(--bad)}
.tiles{display:flex;gap:26px;flex-wrap:wrap}.tile b{display:block;font-size:20px}
.tile span{color:var(--mute);font-size:13px}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--mute);font-weight:600;font-size:12.5px;text-transform:uppercase;letter-spacing:.03em}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.b{display:inline-block;min-width:46px;text-align:center;padding:1px 8px;border-radius:5px;font-size:12px;
font-weight:700;color:#fff}
.b.pass{background:var(--ok)}.b.fail{background:var(--bad)}.b.warn{background:var(--warn)}
.b.info{background:var(--info)}
img{max-width:100%;height:auto;border-radius:6px;background:#fff}
.scroll{overflow-x:auto}.mute{color:var(--mute)}
ul{margin:6px 0;padding-left:20px}footer{margin-top:40px;color:var(--mute);font-size:13px}
"""


def _e(x):
    return html.escape(str(x))


def _num(v, fmt="{:.4g}"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return fmt.format(v)


def _img(png, alt):
    return (f'<div class="scroll"><img alt="{_e(alt)}" '
            f'src="data:image/png;base64,{base64.b64encode(png).decode()}"></div>')


def _checks_table(checks, group=False, numbers=None):
    rows = ["<table><tr><th></th>" + ("<th class=n>mark</th>" if numbers else "")
            + ("<th>where</th>" if group else "") + "<th>check</th><th class=n>value</th><th class=n>limit</th><th>note</th></tr>"]
    for c in checks:
        val = _num(c.value) + (f" {_e(c.unit)}" if c.value is not None else "")
        lim = "" if c.limit is None else f"{'&ge; ' if c.bound == 'min' else ''}{c.limit:g} {_e(c.unit)}"
        rows.append(f'<tr><td><span class="b {c.status}">{c.status.upper()}</span></td>'
                    + (f"<td class=n><b>{numbers.get(id(c), '')}</b></td>" if numbers else "")
                    + (f"<td>{_e(c.group)}</td>" if group else "") + f'<td>{_e(c.name)}</td>'
                    f"<td class=n>{val}</td><td class=n>{lim}</td><td class=mute>{_e(c.detail)}</td></tr>")
    rows.append("</table>")
    return "".join(rows)


def figures(result):
    """PNG figures of a run as ``{name: bytes}`` (empty without matplotlib)."""
    try:
        from . import viz
        viz._plt()
    except Exception:
        return {}
    lay = result.layout
    out = {"layers": viz.fig_layers(lay)}
    png, numbered = viz.fig_findings(lay, result.checks)
    if png:
        out["findings"] = png
        result.finding_numbers = {id(c): k for k, c in numbered}
    for label, r in result.dc.items():
        if r is None:
            continue
        refs = sorted(getattr(r, "refs", None) or [])
        out[f"dc_{label}"] = viz.fig_dc(r, lay, refs)
    if result.thermal is not None:
        out["thermal"] = viz.fig_thermal(result.thermal, lay)
    if result.zscan is not None and result.zscan.segments:
        out["impedance"] = viz.fig_zscan(result.zscan, lay)
    if result.transient is not None:
        out["transient"] = viz.fig_transient(result.transient)
    for net, (r, spec) in result.pdn.items():
        tgt = spec.get("target_mohm")
        out[f"pdn_{net}"] = viz.fig_pdn(r, tgt * 1e-3 if tgt else None, spec.get("f_max_hz"),
                                        r.suggested)
    for net, t in result.tolerance.items():
        out[f"tol_{net}"] = viz.fig_tolerance(t)
    for k, (r, spec) in enumerate(result.channels):
        out[f"chan_{k}"] = viz.fig_channel(r, spec.get("max_insertion_loss_db"), spec.get("min_return_loss_db"),
                                           spec.get("f_max_hz"))
        if r.eye is not None:
            out[f"eye_{k}"] = viz.fig_eye(r.eye, r.net + (f" / {r.partner}" if r.partner else ""))
    return out


def _inputs(result):
    """What the run was told: limits, loads and cooling, so a report can be read on its own."""
    from .project import DEFAULT_LIMITS
    proj = result.project or {}
    lim = dict(DEFAULT_LIMITS)
    lim.update(proj.get("limits") or {})
    given = set(proj.get("limits") or {})
    p = ["<h2>Inputs of this run</h2><div class=card>"]
    if proj.get("_file"):
        p.append(f"<p class=mute>Project file {_e(os.path.basename(str(proj['_file'])))}.</p>")
    p.append("<h3>Limits</h3><table><tr><th>limit</th><th class=n>value</th><th>from</th></tr>")
    for k, v in lim.items():
        if v is not None:
            p.append(f"<tr><td>{_e(k)}</td><td class=n>{_e(v)}</td>"
                     f"<td class=mute>{'project' if k in given else 'default'}</td></tr>")
    p.append("</table>")
    rails = [r for r in proj.get("rails") or [] if isinstance(r, dict)]
    if rails:
        p.append("<h3>Rails</h3><table><tr><th>net</th><th>sources</th><th>loads</th></tr>")
        for r in rails:
            src = ", ".join(f"{s.get('pads')} {s.get('voltage', 0):g} V" for s in r.get("sources") or [])
            snk = ", ".join(f"{s.get('pads')} {s.get('current', 0):g} A" for s in r.get("sinks") or [])
            p.append(f"<tr><td>{_e(r.get('net'))}</td><td>{_e(src)}</td><td>{_e(snk)}</td></tr>")
        p.append("</table>")
    tp = proj.get("thermal")
    if isinstance(tp, dict):
        air = (f"air at {tp['airflow_m_s']:g} m/s" if tp.get("airflow_m_s") else
               f"convection {tp.get('h_top', 10.0):g} W/m²K on top and {tp.get('h_bot', 10.0):g} W/m²K underneath")
        parts = ", ".join(f"{c.get('ref')} {c.get('power_w', 0):g} W" for c in tp.get("components") or [])
        p.append(f"<h3>Cooling</h3><p class=mute>Ambient {tp.get('ambient_c', 25.0):g} °C, {_e(air)}, "
                 f"emissivity {tp.get('emissivity', 0.9):g}"
                 + (f", {len(tp['edge_sinks'])} cooled edges" if tp.get("edge_sinks") else "")
                 + (f", {len(tp['mounts'])} mounts" if tp.get("mounts") else "")
                 + (f". Dissipation: {_e(parts)}" if parts else "") + ".</p>")
    p.append("</div>")
    return "".join(p)


def html_report(result, figs=None):
    """The whole run as one HTML page with embedded figures."""
    from . import __version__
    figs = figures(result) if figs is None else figs
    lay = result.layout
    ys = -1.0 if getattr(lay, "y_down", False) else 1.0      # y as the layout file counts it
    x0, y0, x1, y1 = lay.bbox
    n_fail = len(result.failed)
    n_warn = sum(c.status == "warn" for c in result.checks)
    n_pass = sum(c.status == "pass" for c in result.checks)
    n_info = sum(c.status == "info" for c in result.checks)
    verdict = "pass" if result.passed else "fail"
    p = [f"<!doctype html><html lang=en><head><meta charset=utf-8>"
         f"<meta name=viewport content='width=device-width,initial-scale=1'>"
         f"<title>{_e(result.name)} - fempcb report</title><style>{_CSS}</style></head><body><main>",
         f"<h1>{_e(result.name)}</h1>",
         f"<div class=sub>{_e(result.board_file.replace(chr(92), '/').split('/')[-1])} · "
         f"{datetime.datetime.now():%Y-%m-%d %H:%M} · fempcb {__version__}</div>",
         f'<div class="card verdict"><span class="big {verdict}">{verdict.upper()}</span><div class=tiles>'
         f"<div class=tile><b>{n_pass}</b><span>limits met</span></div>"
         f"<div class=tile><b>{n_fail}</b><span>failed</span></div>"
         f"<div class=tile><b>{n_warn}</b><span>could not be evaluated</span></div>"
         f"<div class=tile><b>{n_info}</b><span>values without a limit</span></div>"
         f"<div class=tile><b>{(x1 - x0) * 1e3:.1f} × {(y1 - y0) * 1e3:.1f} mm</b><span>board</span></div>"
         f"<div class=tile><b>{len(lay.copper_layers)}</b><span>copper layers</span></div>"
         f"<div class=tile><b>{len(lay.nets)}</b><span>nets</span></div></div></div>"]
    if result.failed:
        numbers = getattr(result, "finding_numbers", None) if "findings" in figs else None
        p.append("<div class=card><h3>What fails</h3>" + _checks_table(result.failed, group=True, numbers=numbers)
                 + (_img(figs["findings"], "failed checks on the board") if "findings" in figs else "") + "</div>")

    groups = []
    for c in result.checks:
        if c.group not in groups:
            groups.append(c.group)

    for net, r in result.dc.items():
        if r is None:
            continue
        p.append(f"<h2>Rail {_e(net)}: DC drop</h2><div class=card>")
        p.append(_checks_table([c for c in result.checks if c.group == f"rail {net}"]))
        p.append("<h3>Sources and loads</h3><table><tr><th>end</th><th class=n>current (A)</th>"
                 "<th class=n>voltage (V)</th><th class=n>drop (mV)</th><th class=n>drop (%)</th></tr>")
        for k, v in r.source_voltage.items():
            p.append(f"<tr><td>source {_e(k)}</td><td class=n>{r.source_current[k]:.3f}</td>"
                     f"<td class=n>{v:.4f}</td><td></td><td></td></tr>")
        ret = net.startswith("return of ") or r.v_nom == 0 or max(r.source_voltage.values(), default=1.0) == 0.0
        for k, (mean, vmin) in r.sink_voltage.items():
            d = r.v_max - vmin
            if ret:                                  # a ground return: the loads sit above the 0 V reference
                p.append(f"<tr><td>load {_e(k)}</td><td class=n>{r.sink_current[k]:.3f}</td>"
                         f"<td class=n>{d:.4f}</td><td class=n>{d * 1e3:.2f}</td><td></td></tr>")
                continue
            p.append(f"<tr><td>load {_e(k)}</td><td class=n>{r.sink_current[k]:.3f}</td><td class=n>{vmin:.4f}</td>"
                     f"<td class=n>{d * 1e3:.2f}</td><td class=n>{100 * d / r.v_nom:.3f}</td></tr>")
        p.append("</table>")
        if r.vias:
            p.append("<h3>Busiest vias and plated holes</h3><table><tr><th>kind</th><th class=n>x (mm)</th>"
                     "<th class=n>y (mm)</th><th class=n>drill (mm)</th><th class=n>current (A)</th></tr>")
            for v in r.vias[:8]:
                p.append(f"<tr><td>{_e(v.kind)} {_e(v.name)}</td><td class=n>{v.x * 1e3:.2f}</td>"
                         f"<td class=n>{ys * v.y * 1e3:.2f}</td><td class=n>{v.drill * 1e3:.2f}</td>"
                         f"<td class=n>{v.current:.3f}</td></tr>")
            p.append("</table>")
        if f"dc_{net}" in figs:
            p.append(_img(figs[f"dc_{net}"], f"voltage drop and current density of {net}"))
        p.append("</div>")

    if result.thermal is not None:
        t = result.thermal
        p.append("<h2>Board temperature</h2><div class=card>")
        p.append(_checks_table([c for c in result.checks if c.group == "thermal"]))
        p.append(f"<p class=mute>Heat in {t.power_in:.3f} W = convection {t.power_convected + 0.0:.3f} W + radiation "
                 f"{t.power_radiated:.3f} W + chassis {t.power_to_sinks:.3f} W."
                 + (f" Copper loss and temperature solved together in {result.iterations} iterations."
                    if result.iterations > 1 else "") + "</p>")
        bp = getattr(result, "board_props", None)
        if bp:
            cov = ", ".join(f"{_e(q['name'])} {100 * q['coverage']:.0f} %" for q in bp["layers"] if q["kind"] == "copper")
            p.append(f"<p class=mute>The board as one block, for an airflow model: {bp['k_inplane']:.1f} W/mK in "
                     f"the plane, {bp['k_through']:.2f} W/mK through it; copper coverage {cov}.</p>")
        if t.components:
            p.append("<table><tr><th>part</th><th class=n>power (W)</th><th class=n>board (°C)</th>"
                     "<th class=n>case (°C)</th><th class=n>junction (°C)</th><th class=n>limit (°C)</th></tr>")
            for c in sorted(t.components, key=lambda q: -q.junction):
                p.append(f"<tr><td>{_e(c.ref)}</td><td class=n>{c.power:.3g}</td><td class=n>{c.board:.1f}</td>"
                         f"<td class=n>{c.case:.1f}</td><td class=n>{c.junction:.1f}</td>"
                         f"<td class=n>{_num(c.limit, '{:.0f}')}</td></tr>")
            p.append("</table>")
        if "thermal" in figs:
            p.append(_img(figs["thermal"], "board temperature"))
        if "transient" in figs:
            p.append("<h3>Warm-up after switch-on</h3>" + _img(figs["transient"], "warm-up curves"))
        p.append("</div>")

    if result.zscan is not None:
        z = result.zscan
        p.append("<h2>Track impedance</h2><div class=card>")
        zc = [c for c in result.checks if c.group == "impedance"]
        if zc:
            p.append(_checks_table(zc))
        p.append(f"<p class=mute>{len(z.nets)} nets, {len(z.segments)} track segments, "
                 f"{z.solved} distinct cross-sections solved with the field solver.</p>")
        p.append("<table><tr><th>net</th><th class=n>length (mm)</th><th class=n>Z0 min</th><th class=n>Z0 max</th>"
                 "<th class=n>Zdiff</th><th class=n>delay (ps)</th><th>layers</th><th>notes</th></tr>")
        for n in sorted(z.nets.values(), key=lambda q: -q.length)[:60]:
            notes = []
            if n.unreferenced > 0:
                notes.append(f"{n.unreferenced * 1e3:.1f} mm without a reference plane")
            if n.gap_length > 0:
                notes.append(f"{n.gap_length * 1e3:.1f} mm over a plane gap")
            p.append(f"<tr><td>{_e(n.net)}</td><td class=n>{n.length * 1e3:.1f}</td><td class=n>{_num(n.z_min, '{:.1f}')}</td>"
                     f"<td class=n>{_num(n.z_max, '{:.1f}')}</td><td class=n>{_num(n.z_diff, '{:.1f}')}</td>"
                     f"<td class=n>{n.delay * 1e12:.0f}</td><td>{_e(', '.join(n.layers))}</td>"
                     f"<td class=mute>{_e('; '.join(notes))}</td></tr>")
        p.append("</table>")
        if len(z.nets) > 60:
            p.append(f"<p class=mute>Longest 60 of {len(z.nets)} nets shown; the JSON output has all of them.</p>")
        if "impedance" in figs:
            p.append(_img(figs["impedance"], "track impedance"))
        p.append("</div>")

    for net, (r, spec) in result.pdn.items():
        p.append(f"<h2>Rail {_e(net)}: plane impedance</h2><div class=card>")
        p.append(_checks_table([c for c in result.checks if c.group == f"plane impedance {net}"]))
        p.append(f"<p class=mute>{_e(r.layers[0])} over {_e(r.layers[1])}: {r.area * 1e4:.2f} cm², "
                 f"{r.separation * 1e6:.0f} µm apart, εr {r.eps_r:.2f}, plane capacitance "
                 f"{r.c_plane * 1e9:.2f} nF, {len(r.decaps)} decoupling capacitors.</p>")
        if f"pdn_{net}" in figs:
            p.append(_img(figs[f"pdn_{net}"], f"plane impedance of {net}"))
        rows = [(port, f, z) for port in r.z for f, z in r.resonances(port)[:6]]
        if rows:
            p.append("<h3>Anti-resonances</h3><table><tr><th>port</th><th class=n>frequency (MHz)</th>"
                     "<th class=n>|Z| (Ω)</th></tr>")
            for port, f, z in rows:
                p.append(f"<tr><td>{_e(port)}</td><td class=n>{f / 1e6:.1f}</td><td class=n>{z:.3g}</td></tr>")
            p.append("</table>")
        if r.decaps:
            p.append("<h3>Capacitors in the model</h3><table><tr><th>part</th><th class=n>C</th>"
                     "<th class=n>ESR (mΩ)</th><th class=n>loop (nH)</th><th class=n>self-resonance (MHz)</th>"
                     "<th>loop made of</th></tr>")
            for c in r.decaps[:40]:
                cv = f"{c.c * 1e6:g} µF" if c.c >= 1e-6 else f"{c.c * 1e9:g} nF"
                p.append(f"<tr><td>{_e(c.name)}</td><td class=n>{cv}</td><td class=n>{c.esr * 1e3:g}</td>"
                         f"<td class=n>{c.esl * 1e9:.2f}</td><td class=n>{c.srf / 1e6:.2f}</td>"
                         f"<td class=mute>{_e(c.mount)}</td></tr>")
            p.append("</table>")
        p.append("</div>")

    for k, (r, spec) in enumerate(result.channels):
        p.append(f"<h2>{_e(r.net)}{' / ' + _e(r.partner) + ' (differential)' if r.partner else ''}: "
                 f"route from {_e(r.start)} to {_e(r.end)}</h2><div class=card>")
        p.append(_checks_table([c for c in result.checks if c.group == f"channel {r.net}"]))
        vias = sum(q.kind == "via" for q in r.sections)
        bare = sum(q.length for q in r.sections if q.kind == "bare")
        p.append(f"<p class=mute>{r.length * 1e3:.1f} mm in {len(r.sections)} pieces, {vias} vias"
                 + (f", {bare * 1e3:.1f} mm without a reference plane" if bare else "")
                 + (f", referred to {r.z_ref:g} Ω differential; where the two tracks run side by side the piece "
                    f"carries the odd mode of the pair" if r.partner else "")
                 + ". Each piece is a transmission line with the cross-section it has on the board; "
                   "a via is a coaxial line with the unused rest of its barrel as an open stub."
                 + (f" Longest stub {r.worst_stub.length * 1e3:.2f} mm, quarter-wave resonance "
                    f"{r.worst_stub.resonance / 1e9:.1f} GHz." if r.stubs else "") + "</p>")
        if f"chan_{k}" in figs:
            p.append(_img(figs[f"chan_{k}"], "insertion and return loss"))
        if f"eye_{k}" in figs:
            p.append(_img(figs[f"eye_{k}"], "eye diagram"))
            p.append("<p class=mute>Eye of the route alone for a PRBS7 pattern: matched driver and receiver, "
                     "no package, crosstalk, jitter or equalisation.</p>")
        p.append("</div>")

    if result.timing:
        p.append("<h2>Delay matching</h2><div class=card>")
        p.append(_checks_table([c for c in result.checks if c.group == "timing"]))
        p.append("<p class=mute>Delay of each net over its routed tracks, every segment at the speed of its own "
                 "cross-section, plus the via barrels between the layers it changes on.</p>")
        for g in result.timing:
            p.append(f"<h3>{_e(g.name)}</h3><table><tr><th>net</th><th>layers</th><th class=n>track (mm)</th>"
                     "<th class=n>vias</th><th class=n>delay (ps)</th><th class=n>against the slowest (ps)</th>"
                     "<th class=n>track to add (mm)</th></tr>")
            for n in g.nets[:40]:
                p.append(f"<tr><td>{_e(n.net)}</td><td>{_e(', '.join(n.layers))}</td>"
                         f"<td class=n>{n.length * 1e3:.2f}</td><td class=n>{n.vias}</td>"
                         f"<td class=n>{n.delay * 1e12:.1f}</td><td class=n>{n.behind * 1e12 + 0.0:.1f}</td>"
                         f"<td class=n>{n.add_length * 1e3:.2f}</td></tr>")
            p.append("</table>")
        p.append("</div>")

    if result.return_vias is not None:
        rv = result.return_vias
        p.append("<h2>Return path at signal vias</h2><div class=card>")
        p.append(_checks_table([c for c in result.checks if c.group == "return vias"]))
        p.append("<p class=mute>Where a signal changes layer and the two layers look at different planes of one "
                 "net, the return current needs a via of that net beside the signal via. Where the planes belong "
                 "to different nets only a capacitor can carry it.</p>")
        rows = sorted((v for v in rv.vias if v.kind == "stitch"),
                      key=lambda v: -(v.distance if v.distance is not None else 1.0))[:25]
        rows += [v for v in rv.vias if v.kind == "split"][:15]
        if rows:
            p.append("<table><tr><th>net</th><th class=n>at (mm)</th><th>layers</th><th>reference</th>"
                     "<th class=n>nearest return via (mm)</th></tr>")
            for v in rows:
                ref = (f"{_e(v.net_a or v.net_b)}: {_e(v.plane_a)} → {_e(v.plane_b)}" if v.kind == "stitch" else
                       f"{_e(v.net_a)} ({_e(v.plane_a)}) → {_e(v.net_b)} ({_e(v.plane_b)})")
                d = ("needs a capacitor" if v.kind == "split" else
                     "none" if v.distance is None else f"{v.distance * 1e3:.2f}")
                p.append(f"<tr><td>{_e(v.net)}</td><td class=n>{v.x * 1e3:.1f}, {ys * v.y * 1e3:.1f}</td>"
                         f"<td>{_e(v.layer_a)} → {_e(v.layer_b)}</td><td>{ref}</td><td class=n>{d}</td></tr>")
            p.append("</table>")
        p.append("</div>")

    if result.clearance is not None:
        p.append("<h2>Clearance between nets at different voltages</h2><div class=card>")
        p.append(_checks_table([c for c in result.checks if c.group == "clearance"]))
        p.append("<p class=mute>Smallest copper-to-copper distance on each layer between nets with a voltage "
                 "between them, against the spacing of IPC-2221B table 6-1 (or the one given). Spacing on a "
                 "layer only: not creepage over a slot, not the distance through the dielectric.</p>")
        if result.clearance.spacings:
            p.append("<table><tr><th>net</th><th>net</th><th class=n>voltage (V)</th><th>layer</th>"
                     "<th class=n>spacing (mm)</th><th class=n>required (mm)</th><th class=n>at (mm)</th></tr>")
            for s in result.clearance.spacings[:30]:
                p.append(f"<tr><td>{_e(s.net_a)}</td><td>{_e(s.net_b)}</td><td class=n>{s.volts:g}</td>"
                         f"<td>{_e(s.layer)}</td><td class=n>{s.distance * 1e3:.3f}</td>"
                         f"<td class=n>{s.required * 1e3:.3f}</td>"
                         f"<td class=n>{s.x * 1e3:.1f}, {ys * s.y * 1e3:.1f}</td></tr>")
            p.append("</table>")
        p.append("</div>")

    if result.crosstalk is not None:
        x = result.crosstalk
        p.append("<h2>Crosstalk between neighbouring tracks</h2><div class=card>")
        p.append(_checks_table([c for c in result.checks if c.group == "crosstalk"]))
        p.append(f"<p class=mute>Tracks of different nets that run parallel on a layer are solved as a coupled "
                 f"line on the board's stackup. Noise on a matched victim as a share of the aggressor's swing, "
                 f"for a {x.rise_time * 1e12:g} ps rise time.</p>")
        if x.couplings:
            p.append("<table><tr><th>victim</th><th>aggressor</th><th>layer</th><th class=n>side by side (mm)</th>"
                     "<th class=n>gap (mm)</th><th class=n>near end (%)</th><th class=n>far end (%)</th>"
                     "<th class=n>at (mm)</th></tr>")
            for c in x.couplings[:20]:
                p.append(f"<tr><td>{_e(c.victim)}</td><td>{_e(c.aggressor)}</td><td>{_e(c.layer)}</td>"
                         f"<td class=n>{c.length * 1e3:.1f}</td><td class=n>{c.gap * 1e3:.2f}</td>"
                         f"<td class=n>{100 * c.next:.2f}</td><td class=n>{100 * c.fext:.2f}</td>"
                         f"<td class=n>{c.x * 1e3:.1f}, {ys * c.y * 1e3:.1f}</td></tr>")
            p.append("</table>")
            if len(x.couplings) > 20:
                p.append(f"<p class=mute>{len(x.couplings) - 20} weaker pairs are in the JSON result.</p>")
        p.append("</div>")

    for net, t in result.tolerance.items():
        kind = "Zdiff" if t.gap is not None else "Z0"
        p.append(f"<h2>{_e(net)}: impedance under manufacturing tolerances</h2><div class=card>"
                 f"<p>{kind} on {_e(t.layer)}, width {t.width * 1e6:.0f} µm"
                 + (f", gap {t.gap * 1e6:.0f} µm" if t.gap is not None else "")
                 + f": nominal {t.nominal:.1f} Ω, 3-sigma range {t.p_low:.1f} … {t.p_high:.1f} Ω"
                 + (f", {100 * t.yield_fraction:.2f} % of boards inside {t.target:g} Ω ± {t.tolerance_percent:g} %"
                    if t.yield_fraction is not None else "") + ".</p>"
                 "<table><tr><th>parameter at its +3 sigma limit</th><th class=n>change (Ω)</th></tr>")
        for k, v in sorted(t.sensitivity.items(), key=lambda q: -abs(q[1])):
            p.append(f"<tr><td>{_e(k)}</td><td class=n>{v:+.2f}</td></tr>")
        p.append("</table>")
        if f"tol_{net}" in figs:
            p.append(_img(figs[f"tol_{net}"], "impedance distribution"))
        p.append("</div>")

    p.append("<h2>Board</h2><div class=card><table><tr><th>layer</th><th>kind</th><th class=n>thickness (µm)</th>"
             "<th class=n>εr</th><th class=n>tan δ</th><th>material</th></tr>")
    for l in lay.stackup:
        di = l.kind != "copper"
        p.append(f"<tr><td>{_e(l.name)}</td><td>{_e(l.kind)}</td><td class=n>{l.thickness * 1e6:.0f}</td>"
                 f"<td class=n>{f'{l.eps_r:.2f}' if di else ''}</td><td class=n>{f'{l.tand:.3f}' if di else ''}</td>"
                 f"<td>{_e(l.material)}</td></tr>")
    p.append("</table>")
    if "layers" in figs:
        p.append(_img(figs["layers"], "copper layers"))
    p.append("</div>")

    p.append(_inputs(result))
    if result.warnings:
        seen = list(dict.fromkeys(result.warnings))
        p.append("<h2>Warnings</h2><div class=card><ul>" + "".join(f"<li>{_e(w)}</li>" for w in seen)
                 + "</ul></div>")
    if not figs:
        p.append("<p class=mute>Install matplotlib to get the maps in this report.</p>")
    times = ", ".join(f"{k} {v:.1f} s" for k, v in result.timings.items())
    p.append(f"<footer>Generated by fempcb {__version__} ({times}). Models: raster finite-difference copper "
             "sheets joined by via barrels for DC drop; layered copper-map conduction with convection and "
             "radiation for temperature; 2-D quasi-TEM finite elements for impedance. These are first-pass "
             "engineering estimates, not a substitute for measurement.</footer></main></body></html>")
    return "".join(p)


def junit_xml(result):
    """JUnit XML: one test case per check, failures where a limit is broken."""
    cases = []
    for c in result.checks:
        name = quoteattr(c.name)
        cls = quoteattr(f"fempcb.{c.group}")
        val = "n/a" if c.value is None else f"{c.value:.6g} {c.unit}"
        body = ""
        if c.status == "fail":
            msg = (f"{val} is {'under the minimum' if c.bound == 'min' else 'over the limit'} "
                   f"{c.limit:g} {c.unit}" if c.value is not None and c.limit is not None
                   else c.detail or c.name)
            body = f"<failure message={quoteattr(msg)}>{escape(c.detail or msg)}</failure>"
        elif c.status == "warn":
            body = f"<skipped message={quoteattr(c.detail or 'not evaluated')}/>"
        else:
            body = f"<system-out>{escape(val + ' ' + c.detail)}</system-out>"
        cases.append(f"  <testcase classname={cls} name={name}>{body}</testcase>")
    n_fail = len(result.failed)
    n_skip = sum(c.status == "warn" for c in result.checks)
    total = sum(result.timings.values())
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<testsuite name={quoteattr(result.name if result.name.lower().startswith("fempcb") else "fempcb " + result.name)} tests="{len(result.checks)}" '
            f'failures="{n_fail}" skipped="{n_skip}" time="{total:.2f}">\n' + "\n".join(cases) + "\n</testsuite>\n")


def write_reports(result, html_path=None, json_path=None, junit_path=None):
    """Write whichever outputs are named; returns the list of files."""
    done = []
    if html_path:
        with open(html_path, "w", encoding="utf-8") as fh:
            fh.write(html_report(result))
        done.append(html_path)
    if json_path:
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(result.to_dict(), fh, indent=1)
        done.append(json_path)
    if junit_path:
        with open(junit_path, "w", encoding="utf-8") as fh:
            fh.write(junit_xml(result))
        done.append(junit_path)
    return done


def compare_results(old, new, threshold=0.02):
    """Compare two result dictionaries (the ``--json`` output of two runs,
    e.g. two revisions of a board).

    Returns ``(text, regressions)``: a line per check whose status changed or
    whose value moved by more than ``threshold`` (relative), and the number
    of checks that went from passing to failing or appeared as failures.
    """
    a = {(c["group"], c["name"]): c for c in old["checks"]}
    b = {(c["group"], c["name"]): c for c in new["checks"]}
    lines, worse, better = [], 0, 0
    notes = []
    ia, ib = old.get("inputs"), new.get("inputs")
    if isinstance(ia, dict) and isinstance(ib, dict):
        fa = {**{k: v for k, v in ia.items() if k != "limits"}, **{f"limit {k}": v for k, v in (ia.get("limits") or {}).items()}}
        fb = {**{k: v for k, v in ib.items() if k != "limits"}, **{f"limit {k}": v for k, v in (ib.get("limits") or {}).items()}}
        for k in list(fa) + [q for q in fb if q not in fa]:
            if fa.get(k) != fb.get(k):
                notes.append(f"  input    {k}: {fa.get(k, 'not set')} -> {fb.get(k, 'not set')}")

    def stem(key):          # "drop at U3" and "drop at U2" are one check whose worst place moved
        return (key[0], key[1].rsplit(" at ", 1)[0]) if key[0].startswith("rail ") and " at " in key[1] else None
    lone_a = [k for k in a if k not in b and stem(k)]
    lone_b = [k for k in b if k not in a and stem(k)]
    moved_to = {}
    for k in lone_a:
        same = [q for q in lone_b if stem(q) == stem(k)]
        if len(same) == 1 and sum(stem(q) == stem(k) for q in lone_a) == 1:
            moved_to[k] = same[0]
    taken = set(moved_to.values())
    for key in list(a) + [k for k in b if k not in a and k not in taken]:
        ca, cb = a.get(key), b.get(moved_to.get(key, key))
        label = f"{key[0]}: {key[1]}"
        if key in moved_to:
            label += " -> at " + moved_to[key][1].rsplit(" at ", 1)[1]
        if cb is None:
            lines.append(f"  gone     {label}")
            continue
        val = "n/a" if cb["value"] is None else f"{cb['value']:.4g} {cb['unit']}"
        if ca is None:
            lines.append(f"  new      {label}: {val} [{cb['status']}]")
            worse += cb["status"] == "fail"
            continue
        va, vb = ca["value"], cb["value"]
        moved = (va is not None and vb is not None
                 and abs(vb - va) > threshold * max(abs(va), abs(vb), 1e-30))
        if ca["status"] != cb["status"]:
            if cb["status"] == "fail":
                worse += 1
                tag = "WORSE   "
            elif ca["status"] == "fail":
                better += 1
                tag = "fixed   "
            else:
                tag = "changed "
            was = "n/a" if va is None else f"{va:.4g}"
            lines.append(f"  {tag} {label}: {was} -> {val} [{ca['status']} -> {cb['status']}]")
        elif moved:
            if cb["unit"] == "C" or not va:              # a percentage of a temperature says nothing
                lines.append(f"  moved    {label}: {va:.4g} -> {val}"
                             + (f" ({vb - va:+.1f} K)" if cb["unit"] == "C" else ""))
            else:
                lines.append(f"  moved    {label}: {va:.4g} -> {val} ({100 * (vb - va) / abs(va):+.1f} %)")
    head = (f"{old.get('name', 'old')} -> {new.get('name', 'new')}: {worse} regressions, {better} fixed, "
            f"{len(lines)} differences in {len(b)} checks")
    if notes:
        notes = ["the two runs were not given the same inputs, so not every difference is the board's:"] + notes
    return "\n".join([head] + notes + lines), worse
