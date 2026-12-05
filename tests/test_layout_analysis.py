"""Layout import/export and the layout-driven analyses."""
import importlib.util
import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from fempcb import presets
from fempcb.boardthermal import ThermalAnalysis
from fempcb.cli import main
from fempcb.design import (impedance_on_layer, min_width_for_current, tolerance_analysis,
                           width_for_impedance)
from fempcb.layout import (Component, Layout, Pad, Polygon, StackLayer, Track, Via, read_layout,
                           write_altium_ascii, write_layout)
from fempcb.pdn import DCAnalysis
from fempcb.planepair import PlaneCavity, parse_capacitance, plane_pair, port_at
from fempcb.project import run_project, starter_project
from fempcb.report import html_report, junit_xml
from fempcb.zscan import ImpedanceScan

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(HERE, "..", "examples", "demo")
MM = 1e-3
RHO = 1.724e-8


def _demo_layout():
    spec = importlib.util.spec_from_file_location("make_demo_board", os.path.join(DEMO, "make_demo_board.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.demo_board()


@pytest.fixture(scope="module")
def demo():
    return _demo_layout()


def rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) * MM


def strip_board(length=40.0, width=4.0, layers=1, t=35e-6):
    """A copper strip with a pad at each end, on one or two layers joined by vias."""
    lay = Layout("strip")
    lay.stackup = [StackLayer("F.Cu", "copper", t), StackLayer("core", "dielectric", 1.5e-3, 4.4, 0.02),
                   StackLayer("B.Cu", "copper", t)]
    lay.outline = [rect(-5, -10, length + 5, 10)]
    lay.polygons.append(Polygon("F.Cu", "V", rect(0, -width / 2, length, width / 2)))
    for ref, x in (("A", 0.25), ("B", length - 0.25)):
        c = Component(ref, "", "", x * MM, 0.0, 0.0, "top", ((x - 1) * MM, -2 * MM, (x + 1) * MM, 2 * MM))
        p = Pad("V", ("F.Cu",), x * MM, 0.0, "rect", 0.5 * MM, width * MM, 0.0, 0.0, ref, "1")
        c.pads.append(p)
        lay.pads.append(p)
        lay.components[ref] = c
    return lay


# ------------------------------------------------------------- file formats
def _same_board(a, b):
    assert a.copper_layers == b.copper_layers
    assert sorted(a.nets) == sorted(b.nets)
    assert len(a.tracks) == len(b.tracks)
    assert len(a.vias) == len(b.vias)
    assert len(a.pads) == len(b.pads)
    assert abs(a.thickness - b.thickness) < 1e-6
    assert np.allclose(a.bbox, b.bbox, atol=2e-6)


def test_hyp_round_trip(demo, tmp_path):
    path = str(tmp_path / "demo.hyp")
    write_layout(demo, path)
    back = read_layout(path)
    _same_board(demo, back)
    assert back.components["C3"].value == "4u7"
    assert [round(l.eps_r, 2) for l in back.stackup if l.kind == "dielectric"] == [4.1, 4.5, 4.1]


def test_net_names_with_brackets_survive(tmp_path):
    lay = strip_board(20.0, 4.0)
    odd = "unconnected-(U1-FLT-Pad6)"
    lay.tracks.append(Track("F.Cu", odd, 1 * MM, 6 * MM, 9 * MM, 6 * MM, 0.2e-3))
    lay.tracks.append(Track("F.Cu", "", 1 * MM, 8 * MM, 9 * MM, 8 * MM, 0.2e-3))          # copper with no net
    for name in ("b.hyp", "b.PcbDoc"):
        path = str(tmp_path / name)
        write_layout(lay, path)
        back = read_layout(path)
        assert sorted(back.nets) == sorted([odd, "V"]), name
        assert len(back.tracks) == 2


def test_altium_binary_round_trip(demo, tmp_path):
    path = str(tmp_path / "demo.PcbDoc")
    write_layout(demo, path)
    with open(path, "rb") as fh:
        assert fh.read(8) == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"      # OLE2 compound file
    _same_board(demo, read_layout(path))


def test_altium_ascii_round_trip(demo, tmp_path):
    path = str(tmp_path / "demo_ascii.PcbDoc")
    write_altium_ascii(demo, path)
    _same_board(demo, read_layout(path))


def test_formats_give_the_same_dc_answer(demo, tmp_path):
    drops = []
    for name in ("d.hyp", "d.PcbDoc"):
        path = str(tmp_path / name)
        write_layout(demo, path)
        an = DCAnalysis(read_layout(path), "+3V3", pitch=0.25e-3)
        an.add_source("U1.2", 3.3).add_sink("U2", 2.0).add_sink("U3", 1.0)
        r = an.solve()
        drops.append(r.v_max - r.worst_sink[1])
    assert drops[0] > 1e-3
    assert abs(drops[0] - drops[1]) < 0.03 * drops[0]


def test_unknown_file_is_refused(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    with pytest.raises(ValueError):
        read_layout(str(path))


def test_find_pads(demo):
    assert len(demo.find_pads("U2", "+3V3")) == 2
    assert demo.find_pads("U2.3")[0].net == "GND"
    with pytest.raises(KeyError):
        demo.find_pads("U99")


# ------------------------------------------------------------------ DC drop
def test_strip_resistance_matches_formula():
    lay = strip_board(40.0, 4.0)
    an = DCAnalysis(lay, "V", pitch=0.25e-3)
    an.add_source("A", 1.0).add_sink("B", 2.0)
    r = an.solve()
    length = 40.0 - 0.5 - 0.5                 # between the facing pad edges
    expect = 2.0 * RHO * length * MM / (4.0 * MM * 35e-6)
    drop = r.v_max - r.sink_voltage["B"][0]
    assert abs(drop - expect) < 0.03 * expect
    assert abs(r.j_max - 2.0 / (4.0 * MM * 35e-6)) < 0.05 * r.j_max
    assert abs(r.power - 2.0 * drop) < 0.03 * r.power
    assert abs(sum(r.source_current.values()) - 2.0) < 1e-6


@pytest.mark.parametrize("angle", [0.0, 30.0, 45.0])
@pytest.mark.parametrize("width", [0.2, 0.5])
def test_thin_track_resistance_does_not_depend_on_the_grid(angle, width):
    """Tracks are painted by area coverage: narrower than two cells, and at
    any angle, they keep the resistance of the real track."""
    length = 20.0
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    ratios = []
    for pitch in (0.1e-3, 0.15e-3):
        lay = Layout("t")
        lay.stackup = [StackLayer("F.Cu", "copper", 35e-6)]
        lay.outline = [rect(0, 0, 30, 30)]
        ends = ((5.0, 5.0), (5.0 + length * c, 5.0 + length * s))
        lay.tracks.append(Track("F.Cu", "V", ends[0][0] * MM, ends[0][1] * MM, ends[1][0] * MM, ends[1][1] * MM,
                                width * MM))
        for ref, (x, y) in zip("AB", ends):
            p = Pad("V", ("F.Cu",), x * MM, y * MM, "circle", width * MM, width * MM, 0.0, 0.0, ref, "1")
            comp = Component(ref, "", "", x * MM, y * MM)
            comp.pads.append(p)
            lay.pads.append(p)
            lay.components[ref] = comp
        an = DCAnalysis(lay, "V", pitch=pitch)
        an.add_source("A", 1.0).add_sink("B", 1.0)
        drop = 1.0 - an.solve().sink_voltage["B"][0]
        ratios.append(drop / (RHO * length * MM / (width * MM * 35e-6)))
    assert all(0.95 < r < 1.03 for r in ratios), ratios


@pytest.mark.parametrize("angle", [0.0, 30.0, 45.0])
def test_poured_strip_resistance_does_not_depend_on_the_grid(angle):
    width, length = 1.0, 20.0
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))

    def at(u, v):
        return ((5.07 + u * c - v * s) * MM, (5.07 + u * s + v * c) * MM)
    for pitch in (0.1e-3, 0.15e-3, 0.25e-3):
        lay = Layout("t")
        lay.stackup = [StackLayer("F.Cu", "copper", 35e-6)]
        lay.outline = [rect(0, 0, 30, 30)]
        lay.polygons.append(Polygon("F.Cu", "V", np.array([at(-2, -width / 2), at(length + 2, -width / 2),
                                                          at(length + 2, width / 2), at(-2, width / 2)])))
        for ref, u in (("A", 0.0), ("B", length)):
            x, y = at(u, 0.0)
            p = Pad("V", ("F.Cu",), x, y, "rect", 0.3 * MM, width * MM, angle, 0.0, ref, "1")
            comp = Component(ref, "", "", x, y)
            comp.pads.append(p)
            lay.pads.append(p)
            lay.components[ref] = comp
        an = DCAnalysis(lay, "V", pitch=pitch)
        an.add_source("A", 1.0).add_sink("B", 1.0)
        drop = 1.0 - an.solve().sink_voltage["B"][0]
        ratio = drop / (RHO * (length - 0.3) * MM / (width * MM * 35e-6))
        assert 0.96 < ratio < 1.04, (pitch, ratio)


def test_via_carries_the_current_between_layers():
    lay = strip_board(20.0, 4.0)
    lay.polygons[0] = Polygon("F.Cu", "V", rect(0, -2, 9, 2))            # top half
    lay.polygons.append(Polygon("B.Cu", "V", rect(8, -2, 20, 2)))        # bottom half
    lay.pads[1].layers = ("B.Cu",)
    for y in (-1.0, 1.0):
        lay.vias.append(Via("V", 8.5 * MM, y * MM, 0.8e-3, 0.4e-3, ("F.Cu", "B.Cu")))
    an = DCAnalysis(lay, "V", pitch=0.25e-3)
    an.add_source("A", 1.0).add_sink("B", 3.0)
    r = an.solve()
    assert len(r.vias) == 2
    assert abs(sum(v.current for v in r.vias) - 3.0) < 0.02
    assert abs(r.via_max - 1.5) < 0.1
    barrel = RHO * 1.5e-3 / (np.pi * (0.4e-3 + 25e-6) * 25e-6)           # one barrel, ohms
    assert 0.5 * barrel * 9 / 2 < r.power_vias < 2.0 * barrel * 9 / 2


def test_island_is_reported():
    lay = strip_board(20.0, 4.0)
    lay.polygons.append(Polygon("F.Cu", "V", rect(0, 5, 5, 8)))
    an = DCAnalysis(lay, "V", pitch=0.25e-3)
    an.add_source("A", 1.0).add_sink("B", 1.0)
    assert any("island" in w for w in an.solve().warnings)


def test_unconnected_load_is_reported_not_fatal():
    lay = strip_board(20.0, 4.0)
    lay.polygons.append(Polygon("F.Cu", "V", rect(0, 5, 5, 8)))            # stray copper with a part on it
    c = Component("X", "", "", 2 * MM, 6.5 * MM, 0.0, "top", (1 * MM, 6 * MM, 3 * MM, 7 * MM))
    p = Pad("V", ("F.Cu",), 2 * MM, 6.5 * MM, "rect", 1 * MM, 1 * MM, 0.0, 0.0, "X", "1")
    c.pads.append(p)
    lay.pads.append(p)
    lay.components["X"] = c
    an = DCAnalysis(lay, "V", pitch=0.25e-3)
    an.add_source("A", 1.0).add_sink("B", 1.0).add_sink("X", 0.5)
    r = an.solve()
    assert r.open_sinks == ["X"] and "X" not in r.sink_voltage
    assert abs(sum(r.source_current.values()) - 1.0) < 1e-6
    res = run_project({"board": "x", "rails": [{"net": "V", "sources": [{"pads": "A", "voltage": 1.0}],
                                                "sinks": [{"pads": "B", "current": 1.0},
                                                          {"pads": "X", "current": 0.5}]}]}, layout=lay)
    assert ("rail V", "connection of X") in {(c.group, c.name) for c in res.failed}


def test_return_path_doubles_the_drop_of_a_symmetric_pair():
    length, width = 40.0, 2.0
    lay = strip_board(length, width)
    lay.polygons[0] = Polygon("F.Cu", "V", rect(0, 1, length, 1 + width))
    lay.polygons.append(Polygon("F.Cu", "GND", rect(0, -1 - width, length, -1)))
    for p in lay.pads:
        p.y, p.h = (1 + width / 2) * MM, width * MM
    for ref, x in (("A", 0.25), ("B", length - 0.25)):
        p = Pad("GND", ("F.Cu",), x * MM, -(1 + width / 2) * MM, "rect", 0.5 * MM, width * MM, 0.0, 0.0, ref, "2")
        lay.components[ref].pads.append(p)
        lay.pads.append(p)
    rail = {"net": "V", "sources": [{"pads": "A", "voltage": 1.0}], "sinks": [{"pads": "B", "current": 2.0}],
            "return": True}
    res = run_project({"board": "x", "pitch_mm": 0.25, "rails": [rail]}, layout=lay)
    one_way = 2.0 * 1.724e-8 * (length - 0.5) * MM / (width * MM * 35e-6)
    sup, ret = res.dc["V"], res.dc["GND (return of V)"]
    assert ret.return_of == "V" and ret.nominal == 1.0
    assert sup.v_max - sup.sink_voltage["B"][1] == pytest.approx(one_way, rel=0.04)
    assert ret.v_max - ret.sink_voltage["B"][1] == pytest.approx(one_way, rel=0.04)
    loop = [c for c in res.checks if c.name == "supply plus return drop at B" and c.unit == "%"][0]
    assert loop.value == pytest.approx(100 * 2 * one_way, rel=0.04)
    assert "return of V" in html_report(res, {})
    # a part without a ground pad: the return is left out with a warning
    lay.pads.remove(lay.components["B"].pads.pop())
    res = run_project({"board": "x", "pitch_mm": 0.25, "rails": [rail]}, layout=lay)
    assert set(res.dc) == {"V"} and any("no pad on GND" in w for w in res.warnings)


def test_sink_on_other_net_is_refused(demo):
    an = DCAnalysis(demo, "+3V3")
    with pytest.raises(KeyError):
        an.add_sink("J1", 1.0)


# ------------------------------------------------------------------ thermal
def test_board_energy_balance_and_mean_temperature():
    lay = strip_board(40.0, 4.0)
    th = ThermalAnalysis(lay, pitch=0.5e-3, h_top=12.0, h_bot=8.0, t_amb=30.0)
    th.set_power("A", 0.6)
    r = th.solve()
    assert abs(r.power_convected - 0.6) < 1e-6
    area = 50e-3 * 20e-3
    mean_rise = 0.6 / (20.0 * area)
    top = r.temperature["F.Cu"]
    assert abs(np.nanmean(top) - 30.0 - mean_rise) < 0.15 * mean_rise
    assert r.components[0].junction > np.nanmean(top)


def test_radiation_cools_and_balances():
    lay = strip_board(40.0, 4.0)
    a = ThermalAnalysis(lay, pitch=0.5e-3)
    a.set_power("A", 0.6)
    b = ThermalAnalysis(lay, pitch=0.5e-3, emissivity=0.9)
    b.set_power("A", 0.6)
    ra, rb = a.solve(), b.solve()
    assert rb.t_max < ra.t_max - 3.0
    assert rb.power_radiated > 0.1
    assert abs(rb.power_convected + rb.power_radiated - 0.6) < 2e-3


def test_edge_sink_takes_the_heat_and_junction_node():
    lay = strip_board(40.0, 4.0)
    th = ThermalAnalysis(lay, pitch=0.5e-3)
    th.set_power("A", 1.0, theta_jb=10.0, limit=60.0)
    th.add_edge_sink("left", 25.0)
    r = th.solve()
    c = r.components[0]
    assert abs((c.junction - c.board) - 10.0) < 0.2            # all the heat crosses theta_jb
    assert r.power_to_sinks > 0.1
    assert abs(r.power_to_sinks + r.power_convected - 1.0) < 1e-6
    assert c.ok == (c.junction <= 60.0)


def test_heat_sink_splits_the_heat_by_the_two_resistances():
    lay = strip_board(40.0, 4.0)
    bare = ThermalAnalysis(lay, pitch=0.5e-3, emissivity=0.0, t_amb=30.0)
    bare.set_power("A", 2.0, theta_jb=10.0, theta_jc=2.0)
    hs = ThermalAnalysis(lay, pitch=0.5e-3, emissivity=0.0, t_amb=30.0)
    hs.set_power("A", 2.0, theta_jb=10.0, theta_jc=2.0, theta_sa=8.0)
    cb, ch = bare.solve().components[0], hs.solve().components[0]
    assert ch.junction < cb.junction - 20.0
    up = (ch.junction - 30.0) / (2.0 + 8.0)                    # watts through the sink
    down = (ch.junction - ch.board) / 10.0                     # watts into the board
    assert up + down == pytest.approx(2.0, rel=1e-6)
    assert ch.case == pytest.approx(30.0 + up * 8.0, rel=1e-6)
    with pytest.raises(ValueError):
        hs.set_power("B", 1.0, theta_sa=5.0)


def test_transient_reaches_the_steady_state():
    lay = strip_board(40.0, 4.0)
    th = ThermalAnalysis(lay, pitch=0.5e-3, emissivity=0.8)
    th.set_power("A", 0.4, theta_jb=5.0)
    steady = th.solve()
    tau = th._caps.sum() / (2 * 16.0 * 50e-3 * 20e-3)          # lumped estimate, h about 10 + 6
    tr = th.solve_transient(12 * tau, steps=150)
    h = tr.history
    assert abs(tr.t_max - steady.t_max) < 0.05
    assert np.all(np.diff(h["board_max"]) > -1e-9)             # monotonic warm-up
    assert 0.1 * tau < tr.time_to(0.632) < 1.5 * tau
    assert tr.time_to(0.9, "A") < tr.time_to(0.99, "A")
    short = th.solve_transient(0.2 * tau, steps=20)
    assert short.t_max < steady.t_max - 1.0


# ---------------------------------------------------------------- impedance
def test_scan_matches_the_cross_section_solver(demo):
    scan = ImpedanceScan(demo, nets=["CLK", "USB_*"]).run()
    ref = presets.microstrip(0.2e-3, 0.11e-3, 4.1, 35e-6, 0.018).solve(refine=0.5)
    clk = scan.nets["CLK"]
    assert abs(clk.z_mean - ref.z0) < 0.03 * ref.z0
    assert 2.0e-3 < clk.gap_length < 3.2e-3                    # two crossings of a 1.2 mm slot
    usb = scan.nets["USB_P"]
    assert usb.partner == "USB_N" and 80.0 < usb.z_diff < 105.0
    assert usb.gap_length == 0.0 and usb.unreferenced == 0.0
    assert 150e-12 < usb.delay < 300e-12


def test_track_without_plane_is_unreferenced():
    lay = strip_board(20.0, 4.0)
    lay.tracks.append(Track("F.Cu", "SIG", 0, 6 * MM, 20 * MM, 6 * MM, 0.2e-3))
    r = ImpedanceScan(lay, nets="SIG").run()
    assert abs(r.nets["SIG"].unreferenced - 20e-3) < 1e-6
    assert np.isnan(r.nets["SIG"].z_min)


def test_width_for_impedance_and_tolerance(demo):
    w, z = width_for_impedance(demo, "F.Cu", 50.0, refs=(None, "In1.Cu"))
    assert abs(z - 50.0) < 0.2
    assert abs(impedance_on_layer(demo, "F.Cu", w, refs=(None, "In1.Cu")) - z) < 1e-6
    with pytest.raises(ValueError):
        width_for_impedance(demo, "F.Cu", 200.0, refs=(None, "In1.Cu"))
    t = tolerance_analysis(demo, "F.Cu", w, refs=(None, "In1.Cu"), target=50.0, samples=4000)
    assert t.sensitivity["track width"] < 0 < t.sensitivity["dielectric height"]
    assert t.sensitivity["permittivity"] < 0
    assert t.p_low < 50.0 < t.p_high and 0.5 < t.yield_fraction <= 1.0
    assert 0.2e-3 < min_width_for_current(1.0, 35e-6) < 0.5e-3


def test_routed_net_sparams(demo, tmp_path):
    from fempcb.netline import net_sparams, trace_path
    freqs = np.linspace(1e8, 1e10, 60)
    r = net_sparams(demo, "CLK", "U2.6", "U3.3", freqs)
    assert abs(r.length - 69.8e-3) < 0.2e-3 and all(q.kind == "line" for q in r.sections)
    # one uniform cross-section: the cascade must equal a single line of the total length
    tl = presets.microstrip(0.2e-3, 0.11e-3, 4.1, 35e-6, 0.018).solve(refine=0.5)
    ref = tl.sparams(freqs, r.length)
    assert np.max(np.abs(np.abs(r.s[:, 1, 0]) - np.abs(ref[:, 1, 0]))) < 0.02
    assert np.allclose(r.s[:, 0, 1], r.s[:, 1, 0])                          # reciprocal
    assert np.all(np.abs(r.s[:, 0, 0]) ** 2 + np.abs(r.s[:, 1, 0]) ** 2 <= 1 + 1e-9)   # passive
    assert np.all(np.diff(r.insertion_loss_db()[::10]) > 0)                  # loss grows with frequency
    assert abs(r.delay - r.length * np.sqrt(tl.eps_eff) / 299792458.0) < 5e-12
    with pytest.raises(ValueError):
        trace_path(demo, "+3V3", "U1.2", "U2.1")                             # joined by a pour, not tracks
    mini = read_layout(os.path.join(HERE, "data", "mini_v7.kicad_pcb"))
    kinds = [item[0] for item in trace_path(mini, "VCC", "R1.1", "J1.1")]
    assert kinds == ["track", "track", "via", "track", "track", "track"]
    assert main(["netsp", os.path.join(DEMO, "demo_board.hyp"), "--net", "CLK", "--from", "U2.6", "--to", "U3.3",
                 "--out", str(tmp_path / "clk.s2p")]) == 0
    assert (tmp_path / "clk.s2p").read_text().count("\n") > 300


def test_differential_route_is_the_odd_mode_of_the_pair():
    from fempcb.netline import pair_sparams
    w, gap, h, er, cu = 0.15e-3, 0.15e-3, 0.11e-3, 4.1, 35e-6
    lay = Layout("pair")
    lay.stackup = [StackLayer("F.Cu", "copper", cu), StackLayer("d1", "dielectric", h, er, 0.02),
                   StackLayer("B.Cu", "copper", cu)]
    lay.outline = [rect(0, 0, 80, 20)]
    lay.polygons.append(Polygon("B.Cu", "GND", rect(0, 0, 80, 20)))
    yp, yn = 10 * MM, 10 * MM - w - gap
    lay.tracks.append(Track("F.Cu", "D_P", 10 * MM, yp, 70 * MM, yp, w))
    lay.tracks.append(Track("F.Cu", "D_N", 10 * MM, yn, 68 * MM, yn, w))            # 2 mm shorter
    for ref, x in (("A", 10), ("B", 70)):
        c = Component(ref, "", "", x * MM, 10 * MM, 0.0, "top", ((x - 1) * MM, 9 * MM, (x + 1) * MM, 11 * MM))
        for num, net, px, y in (("1", "D_P", x, yp), ("2", "D_N", x if ref == "A" else 68, yn)):
            p = Pad(net, ("F.Cu",), px * MM, y, "rect", 0.2 * MM, 0.1 * MM, 0.0, 0.0, ref, num)
            c.pads.append(p)
            lay.pads.append(p)
        lay.components[ref] = c
    freqs = np.linspace(1e8, 8e9, 80)
    tl = presets.microstrip(w, h, er, cu, 0.02, n=2, s=gap).solve(refine=0.5)
    pr = tl.pair()
    r = pair_sparams(lay, "D_P", "D_N", "A.1", "B.1", freqs, z_ref=2 * pr["z_odd"])
    assert r.partner == "D_N" and all(q.kind == "pair" for q in r.sections)
    assert r.sections[0].z0 == pytest.approx(pr["z_odd"], rel=0.02)
    # against the four-port solution of the coupled line: Sdd21 = S31 - S41 on a symmetric pair
    s4 = tl.sparams(freqs, 60e-3, z_ref=float(pr["z_odd"]))
    sdd21 = s4[:, 2, 0] - s4[:, 3, 0]
    assert np.max(np.abs(np.abs(r.s[:, 1, 0]) - np.abs(sdd21))) < 0.02
    assert r.return_loss_db().min() > 25                              # matched to its own odd mode
    assert r.skew == pytest.approx(2e-3 * np.sqrt(pr["eps_odd"]) / 299792458.0, rel=0.05)
    assert r.length - r.length_n == pytest.approx(2e-3, rel=1e-6)
    res = run_project({"board": "x", "channels": [{"net": "D_P", "partner": "D_N", "from": "A.1", "to": "B.1",
                                                    "f_max_hz": 4e9, "max_skew_ps": 5.0}]}, layout=lay)
    assert {c.name: c.status for c in res.checks}["skew inside the pair"] == "fail"


def test_via_stub_notch_sits_at_the_quarter_wave_frequency():
    from fempcb.netline import net_sparams
    lay = Layout("stub")
    cu, er = 35e-6, 4.0
    lay.stackup = [StackLayer("F.Cu", "copper", cu), StackLayer("d1", "dielectric", 0.1e-3, er, 0.01),
                   StackLayer("In1.Cu", "copper", cu), StackLayer("d2", "dielectric", 0.2e-3, er, 0.01),
                   StackLayer("In2.Cu", "copper", cu), StackLayer("d3", "dielectric", 2.0e-3, er, 0.01),
                   StackLayer("B.Cu", "copper", cu)]
    lay.outline = [rect(0, 0, 40, 20)]
    lay.polygons.append(Polygon("In1.Cu", "GND", rect(0, 0, 40, 20)))
    lay.polygons.append(Polygon("B.Cu", "GND", rect(0, 0, 40, 20)))
    lay.tracks.append(Track("F.Cu", "S", 5 * MM, 10 * MM, 20 * MM, 10 * MM, 0.18e-3))
    lay.tracks.append(Track("In2.Cu", "S", 20 * MM, 10 * MM, 35 * MM, 10 * MM, 0.15e-3))
    lay.vias.append(Via("S", 20 * MM, 10 * MM, 0.5e-3, 0.25e-3, ("F.Cu", "B.Cu")))
    for ref, x, layer in (("A", 5, "F.Cu"), ("B", 35, "In2.Cu")):
        c = Component(ref, "", "", x * MM, 10 * MM, 0.0, "top", ((x - 1) * MM, 9 * MM, (x + 1) * MM, 11 * MM))
        p = Pad("S", (layer,), x * MM, 10 * MM, "rect", 0.4 * MM, 0.4 * MM, 0.0, 0.0, ref, "1")
        c.pads.append(p)
        lay.pads.append(p)
        lay.components[ref] = c
    stub = 2.0e-3 + cu                                   # middle of In2 to middle of B.Cu
    f_res = 299792458.0 / (4 * stub * np.sqrt(er))
    freqs = np.linspace(0.5 * f_res, 1.5 * f_res, 401)
    r = net_sparams(lay, "S", "A.1", "B.1", freqs)
    assert len(r.stubs) == 1 and r.worst_stub.length == pytest.approx(stub, rel=1e-6)
    assert r.worst_stub.resonance == pytest.approx(f_res, rel=1e-6)
    notch = freqs[int(np.argmax(r.insertion_loss_db()))]
    assert notch == pytest.approx(f_res, rel=0.01) and r.insertion_loss_db().max() > 25
    assert [q.kind for q in r.sections] == ["line", "via", "line"]
    assert np.all(np.abs(r.s[:, 0, 0]) ** 2 + np.abs(r.s[:, 1, 0]) ** 2 <= 1 + 1e-9)
    # back-drilled (the via ends where the route leaves it): no stub, no notch
    lay.vias[0] = Via("S", 20 * MM, 10 * MM, 0.5e-3, 0.25e-3, ("F.Cu", "In2.Cu"))
    r2 = net_sparams(lay, "S", "A.1", "B.1", freqs)
    assert not r2.stubs and r2.insertion_loss_db().max() < 3


def test_crosstalk_coefficients_against_the_four_port_of_the_coupled_line():
    """Slow edges: near end 2 kb w Td, far end |kf| w Td, from the modal solution."""
    tl = presets.microstrip(0.2e-3, 0.11e-3, 4.1, 35e-6, 0.0, n=2, s=0.2e-3, sigma=1e12).solve(refine=0.7)
    p, length = tl.pair(), 0.05
    td = length * np.sqrt(0.5 * (p["eps_odd"] + p["eps_even"])) / 299792458.0
    for f in (2e7, 1e8):
        s = tl.sparams([f], length, z_ref=float(np.sqrt(p["z_odd"] * p["z_even"])))[0]
        wt = 2 * np.pi * f * td
        assert abs(s[1, 0]) == pytest.approx(2 * p["k_next"] * wt, rel=0.02)
        assert abs(s[3, 0]) == pytest.approx(abs(p["k_fext"]) * wt, rel=0.03)


def test_crosstalk_of_two_parallel_microstrips():
    from fempcb.xtalk import CrosstalkScan
    w, gap, h, er, cu = 0.2e-3, 0.2e-3, 0.11e-3, 4.1, 35e-6
    lay = Layout("xt")
    lay.stackup = [StackLayer("F.Cu", "copper", cu), StackLayer("d1", "dielectric", h, er, 0.02),
                   StackLayer("B.Cu", "copper", cu)]
    lay.outline = [rect(0, 0, 120, 20)]
    lay.polygons.append(Polygon("B.Cu", "GND", rect(0, 0, 120, 20)))
    lay.tracks.append(Track("F.Cu", "A", 10 * MM, 10 * MM, 110 * MM, 10 * MM, w))
    lay.tracks.append(Track("F.Cu", "B", 30 * MM, 10 * MM + w + gap, 80 * MM, 10 * MM + w + gap, w))
    lay.tracks.append(Track("F.Cu", "C", 10 * MM, 14 * MM, 110 * MM, 14 * MM, w))        # too far away
    lay.tracks.append(Track("F.Cu", "D", 60 * MM, 5 * MM, 60 * MM, 9.5 * MM, w))         # not parallel
    pair = presets.microstrip(w, h, er, cu, 0.02, n=2, s=gap).solve(refine=0.5).pair()
    td = 50e-3 * np.sqrt(0.5 * (pair["eps_odd"] + pair["eps_even"])) / 299792458.0
    slow = CrosstalkScan(lay, rise_time=5e-9).run()
    assert {(c.victim, c.aggressor) for c in slow.couplings} == {("A", "B"), ("B", "A")}
    c = slow.worst("A")
    assert c.length == pytest.approx(50e-3, rel=1e-6) and c.gap == pytest.approx(gap, rel=1e-6)
    assert c.k_next == pytest.approx(pair["k_next"], rel=0.03)
    assert c.next == pytest.approx(pair["k_next"] * 2 * td / 5e-9, rel=0.03)          # short against the edge
    assert c.fext == pytest.approx(abs(pair["k_fext"]) * td / 5e-9, rel=0.05)
    assert slow.total("A") == pytest.approx((c.next, c.fext))                          # one aggressor only
    fast = CrosstalkScan(lay, nets="A", rise_time=100e-12).run()
    assert [q.victim for q in fast.couplings] == ["A"]
    assert fast.worst().next == pytest.approx(pair["k_next"], rel=0.03)              # saturated
    assert 0.02 < fast.worst().next < 0.08
    # the two tracks of a differential pair do not disturb each other
    for t in lay.tracks[:2]:
        t.net = {"A": "TX_P", "B": "TX_N"}[t.net]
    assert not CrosstalkScan(lay, rise_time=100e-12).run().couplings


# ---------------------------------------------------------- plane impedance
def test_plane_cavity_capacitance_and_resonance():
    a, b, d, er = 0.10, 0.08, 0.1e-3, 4.3
    cav = PlaneCavity.rectangle(a, b, d, er, tand=0.0, h=2e-3, sigma=1e14)
    cav.add_port("corner", 0.0, 0.0)
    f10 = 299792458.0 / (2 * a * np.sqrt(er))
    freqs = np.concatenate([[1e6], np.linspace(0.9 * f10, 1.1 * f10, 201)])
    r = cav.solve(freqs)
    assert abs(abs(r.z["corner"][0]) - 1 / (2 * np.pi * 1e6 * cav.c_plane)) < 1e-3 * abs(r.z["corner"][0])
    peak = freqs[1:][np.argmax(np.abs(r.z["corner"][1:]))]
    assert abs(peak - f10) < 0.01 * f10


def test_suggested_capacitors_meet_the_target():
    from fempcb.planepair import suggest_decaps, typical_esr
    cav = PlaneCavity.rectangle(0.06, 0.04, 0.2e-3, 4.3, tand=0.02, h=2e-3)
    cav.add_port("U", 0.03, 0.02)
    cav.add_decap(0.031, 0.02, 10e-6, 0.01, 1.0e-9)
    freqs = np.logspace(5, 8.5, 160)
    r = cav.solve(freqs)
    target = 0.25 * r.peak("U", f_max=2e8, f_min=1e5)[0]
    sg = suggest_decaps(r, "U", target, 1e5, 2e8)
    assert sg.met and 1 <= sg.count <= 12 and sg.z_after <= target < sg.z_before
    # the same capacitors really in the cavity at the port give the same curve
    for c, n in sg.added:
        for _ in range(n):
            cav.add_decap(0.03, 0.02, c, typical_esr(c), sg.esl)
    again = cav.solve(freqs)
    assert np.max(np.abs(np.abs(again.z["U"]) - np.abs(sg.z)) / np.abs(sg.z)) < 0.02
    hopeless = suggest_decaps(r, "U", 1e-5, 1e5, 2e8, max_caps=4)
    assert not hopeless.met and hopeless.count <= 4 and "not met" in hopeless.text()


def test_decap_lowers_plane_impedance(demo):
    assert parse_capacitance("4u7") == pytest.approx(4.7e-6)
    assert parse_capacitance("100n") == pytest.approx(100e-9)
    assert parse_capacitance("0.1uF") == pytest.approx(1e-7)
    assert parse_capacitance("10k") is None
    cav = plane_pair(demo, "+3V3")
    port_at(cav, demo, "U2")
    assert cav.layers == ("In2.Cu", "B.Cu") and len(cav.decaps) == 5
    freqs = np.logspace(5, 8, 40)
    with_caps = cav.solve(freqs)
    cav.decaps = []
    bare = cav.solve(freqs)
    assert np.all(np.abs(with_caps.z["U2"]) < np.abs(bare.z["U2"]))
    assert with_caps.peak("U2", f_max=1e7)[0] < 0.2


# ------------------------------------------------------- project and report
@pytest.fixture(scope="module")
def demo_result():
    return run_project(os.path.join(DEMO, "demo.fempcb.json"))


def test_demo_project_finds_the_planted_faults(demo_result):
    r = demo_result
    failed = {(c.group, c.name) for c in r.failed}
    assert ("rail +3V3", "current density") in failed
    assert ("rail +3V3", "via current") in failed
    assert ("impedance", "CLK length over a plane gap") in failed
    status = {(c.group, c.name): c.status for c in r.checks}
    assert status[("thermal", "hottest point of the board")] == "pass"
    assert not r.passed and r.iterations >= 2
    assert r.transient is not None and abs(r.transient.t_max - r.thermal.t_max) < 3.0
    assert set(r.dc) == {"+3V3", "+5V", "GND (return of +3V3)"} and "+3V3" in r.pdn and "USB_P" in r.tolerance
    assert status[("channel CLK", "insertion loss up to 3 GHz")] == "pass"
    assert status[("crosstalk", "CLK from RST")] == "fail" and r.crosstalk.worst("CLK").length > 10e-3


def test_reports(demo_result):
    d = demo_result.to_dict()
    json.dumps(d)                                             # serialisable
    assert d["rails"]["+3V3"]["via_current_max_a"] > 1.0
    assert d["thermal"]["power_in_w"] == pytest.approx(
        d["thermal"]["power_convected_w"] + d["thermal"]["power_radiated_w"], rel=2e-3)
    placed = [c for c in d["checks"] if c.get("at")]
    assert len(placed) >= 8 and all(0 <= c["at"]["x_mm"] <= 60 and 0 <= c["at"]["y_mm"] <= 40 for c in placed)
    from fempcb import viz
    png, numbered = viz.fig_findings(demo_result.layout, demo_result.checks)
    assert png[:4] == b"\x89PNG" and len(numbered) >= 6
    assert max(k for k, _ in numbered) < len(numbered)            # neck and via beside it share a mark
    root = ET.fromstring(junit_xml(demo_result))
    assert int(root.get("tests")) == len(demo_result.checks)
    assert int(root.get("failures")) == len(demo_result.failed)
    page = html_report(demo_result, figs={})
    assert page.startswith("<!doctype html>") and "CLK length over a plane gap" in page
    full = html_report(demo_result)
    assert full.count("data:image/png;base64,") >= 5


def test_starter_project_runs(demo):
    proj = starter_project("demo_board.hyp", demo)
    assert [r["net"] for r in proj["rails"]][:1] == ["+3V3"]
    proj.pop("impedance", None)
    res = run_project(proj, layout=demo)
    assert res.dc and res.thermal is not None


def test_bad_project_is_explained(demo):
    with pytest.raises(KeyError):
        run_project({"board": "x", "rails": [{"net": "NOPE", "sources": [], "sinks": []}]}, layout=demo)


# ---------------------------------------------------------------------- CLI
def test_cli_board_commands(tmp_path, capsys):
    assert main(["demo", str(tmp_path)]) == 0
    board = str(tmp_path / "demo_board.hyp")
    assert main(["info", board, "--nets"]) == 0
    assert "likely power rails: +3V3" in capsys.readouterr().out
    assert main(["dcdrop", board, "--net", "+3V3", "--source", "U1.2=3.3", "--sink", "U2=2"]) == 0
    assert "delivers 2.000 A" in capsys.readouterr().out
    assert main(["dcdrop", board, "--net", "NOPE", "--source", "U1.2=3.3", "--sink", "U2=2"]) == 2
    assert main(["heat", board, "--power", "U2=1.0", "--plot", str(tmp_path / "t.png")]) == 0
    assert (tmp_path / "t.png").stat().st_size > 5000
    assert main(["zscan", board, "--nets", "USB_*", "--csv", str(tmp_path / "z.csv")]) == 0
    assert "USB_P" in (tmp_path / "z.csv").read_text()
    assert main(["synth", board, "--layer", "In2.Cu", "--z0", "50"]) == 0
    assert main(["convert", board, str(tmp_path / "out.PcbDoc")]) == 0
    assert main(["init", str(tmp_path / "out.PcbDoc"), "-o", str(tmp_path / "p.json")]) == 0
    capsys.readouterr()


def test_cli_run_exit_code_and_outputs(tmp_path):
    main(["demo", str(tmp_path)])
    proj = json.loads((tmp_path / "demo.fempcb.json").read_text())
    proj.pop("pdn"), proj.pop("impedance")
    (tmp_path / "p.json").write_text(json.dumps(proj))
    code = main(["run", str(tmp_path / "p.json"), "--json", str(tmp_path / "r.json"),
                 "--junit", str(tmp_path / "r.xml")])
    assert code == 1                                          # the demo has faults
    assert (tmp_path / "p.html").stat().st_size > 50_000
    proj["limits"].update(current_density_a_mm2=100.0, via_current_a=5.0)
    proj["crosstalk"]["max_percent"] = 5.0
    (tmp_path / "p.json").write_text(json.dumps(proj))
    assert main(["run", str(tmp_path / "p.json"), "--no-report"]) == 0


def test_cli_run_takes_a_board_and_writes_its_starter_project(tmp_path):
    import shutil
    board = tmp_path / "demo_board.hyp"
    shutil.copy(os.path.join(DEMO, "demo_board.hyp"), board)
    code = main(["run", str(board), "--no-report"])
    proj = json.loads((tmp_path / "demo_board.fempcb.json").read_text())
    assert code in (0, 1) and proj["board"] == "demo_board.hyp" and proj["rails"]
    proj["rails"] = proj["rails"][:1]                             # an edited project beside the board is kept
    proj.pop("thermal", None), proj.pop("impedance", None), proj.pop("crosstalk", None)
    (tmp_path / "demo_board.fempcb.json").write_text(json.dumps(proj))
    main(["run", str(board), "--no-report", "--json", str(tmp_path / "r.json")])
    assert len(json.loads((tmp_path / "r.json").read_text())["rails"]) == 1


def test_cli_compare_revisions(tmp_path, capsys):
    main(["demo", str(tmp_path)])
    proj = json.loads((tmp_path / "demo.fempcb.json").read_text())
    for key in ("pdn", "impedance", "thermal"):
        proj.pop(key)
    proj["rails"] = proj["rails"][:1]
    (tmp_path / "a.json").write_text(json.dumps(proj))
    main(["run", str(tmp_path / "a.json"), "--no-report", "--json", str(tmp_path / "ra.json")])
    proj["rails"][0]["sinks"][0]["current"] = 0.4               # revision B draws less
    (tmp_path / "b.json").write_text(json.dumps(proj))
    main(["run", str(tmp_path / "b.json"), "--no-report", "--json", str(tmp_path / "rb.json")])
    capsys.readouterr()
    assert main(["compare", str(tmp_path / "ra.json"), str(tmp_path / "rb.json")]) == 0
    out = capsys.readouterr().out
    assert "fixed" in out and "0 regressions" in out
    assert main(["compare", str(tmp_path / "rb.json"), str(tmp_path / "ra.json")]) == 1
    assert "WORSE" in capsys.readouterr().out


# ---------------------------------------------------------------------- GUI
def test_gui_serves_and_opens_the_demo():
    from fempcb.gui import make_server
    srv = make_server()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "Run checks" in page
        req = urllib.request.Request(base + "/api/open", data=json.dumps({"path": "__demo__"}).encode())
        out = json.loads(urllib.request.urlopen(req).read())
        assert "+3V3" in out["rails"] and out["project"]["rails"]
        req = urllib.request.Request(base + "/api/guess", data=json.dumps({"board": out["board"], "net": "+5V"}).encode())
        rail = json.loads(urllib.request.urlopen(req).read())["rail"]
        assert rail["sources"][0]["pads"] == "J1" and rail["sinks"][0]["pads"] == "U1"
        png = urllib.request.urlopen(base + "/api/layers.png?board=" + urllib.parse.quote(out["board"])).read()
        assert png[:4] == b"\x89PNG"
        req = urllib.request.Request(base + "/api/open", data=json.dumps({"path": "/no/such.kicad_pcb"}).encode())
        assert "error" in json.loads(urllib.request.urlopen(req).read())
    finally:
        srv.shutdown()
        srv.server_close()


# ------------------------------------------------- real file formats on disk
DATA = os.path.join(HERE, "data")


def _check_mini(lay):
    assert lay.copper_layers == ["F.Cu", "B.Cu"]
    assert lay.nets == ["GND", "VCC"]
    assert len(lay.vias) == 1 and len(lay.pads) == 4 and len(lay.polygons) == 1
    assert sum(t.net == "VCC" for t in lay.tracks) == 5
    assert np.allclose(lay.bbox, (0.0, -20e-3, 40e-3, 0.0), atol=1e-4)       # y is flipped to point up
    assert abs(lay.thickness - 1.58e-3) < 1e-5
    die = [l for l in lay.stackup if l.kind == "dielectric"][0]
    assert die.eps_r == pytest.approx(4.5) and die.thickness == pytest.approx(1.51e-3)
    pads = {p.name: p for p in lay.pads}
    assert np.allclose((pads["R1.1"].x, pads["R1.1"].y), (9.2e-3, -10e-3), atol=1e-6)
    assert np.allclose((pads["J1.2"].x, pads["J1.2"].y), (30e-3, -7.46e-3), atol=1e-6)   # footprint turned 90 deg
    assert pads["J1.1"].drill == pytest.approx(1e-3) and set(pads["J1.1"].layers) == {"F.Cu", "B.Cu"}
    assert pads["R1.2"].net == "GND"
    # 0.5 mm track: 2 + 10.8 mm on top, a via, 5 + 7 + 4.24 mm on the bottom
    an = DCAnalysis(lay, "VCC", pitch=0.1e-3)
    an.add_source("J1.1", 5.0).add_sink("R1.1", 0.2)
    r = an.solve()
    expect = 0.2 * RHO * (2 + 10.8 + 5 + 7 + 4.243) * MM / (0.5e-3 * 35e-6)
    drop = 5.0 - r.sink_voltage["R1.1"][0]
    assert abs(drop - expect) < 0.06 * expect
    assert len(r.vias) >= 1 and abs(r.via_max - 0.2) < 0.01


def test_kicad_7_file():
    lay = read_layout(os.path.join(DATA, "mini_v7.kicad_pcb"))
    _check_mini(lay)
    assert lay.components["R1"].value == "10k" and lay.components["J1"].side == "top"


def test_kicad_new_style_nets_and_properties(tmp_path):
    """KiCad 9/10 write nets by name and the reference as a property."""
    text = open(os.path.join(DATA, "mini_v7.kicad_pcb")).read()
    text = text.replace('(net 1 "VCC")', '(net "VCC")').replace('(net 2 "GND")', '(net "GND")')
    text = text.replace("(net 1)", '(net "VCC")').replace("(net 2)", '(net "GND")')
    text = text.replace('(net 0 "")\n', "").replace('  (net "VCC")\n  (net "GND")\n', "", 1)
    text = text.replace('(fp_text reference "R1"', '(property "Reference" "R1"')
    text = text.replace('(fp_text value "10k"', '(property "Value" "10k"')
    text = text.replace('(fp_text reference "J1"', '(property "Reference" "J1"')
    text = text.replace("(version 20221018)", "(version 20250114)")
    path = tmp_path / "mini_v9.kicad_pcb"
    path.write_text(text)
    lay = read_layout(str(path))
    _check_mini(lay)
    assert lay.components["R1"].value == "10k"


def test_ipc2581_exported_by_kicad():
    """The same board exported by KiCad 10 as IPC-2581 revision C."""
    lay = read_layout(os.path.join(DATA, "mini_ipc2581.xml"))
    _check_mini(lay)
    assert set(lay.components) == {"R1", "J1"}


def test_odb_exported_by_kicad(tmp_path):
    """The same board exported by KiCad 10 as an ODB++ job: zip, folder and tgz."""
    import tarfile
    import zipfile
    path = os.path.join(DATA, "mini_odb.zip")
    lay = read_layout(path)
    _check_mini(lay)
    assert set(lay.components) == {"R1", "J1"} and lay.components["R1"].value == "10k"
    assert lay.components["R1"].bbox is not None and lay.source == "odb++"
    ref = read_layout(os.path.join(DATA, "mini_v7.kicad_pcb"))
    assert {p.name for p in lay.pads} == {p.name for p in ref.pads}
    assert sorted(round(t.length, 5) for t in lay.tracks) == sorted(round(t.length, 5) for t in ref.tracks)
    zipfile.ZipFile(path).extractall(tmp_path / "job")
    assert len(read_layout(str(tmp_path / "job")).tracks) == len(lay.tracks)          # as a folder
    with tarfile.open(tmp_path / "job.tgz", "w:gz") as tf:
        tf.add(tmp_path / "job", arcname="myjob")                                      # job folder inside
    again = read_layout(str(tmp_path / "job.tgz"))
    assert len(again.pads) == len(lay.pads) and again.nets == lay.nets
    # a feature file stored with UNIX compress, as older jobs do
    job = tmp_path / "job" / "steps" / "pcb" / "layers" / "f.cu"
    (job / "features").unlink()
    (job / "features.Z").write_bytes(open(os.path.join(DATA, "mini_fcu_features.Z"), "rb").read())
    packed = read_layout(str(tmp_path / "job"))
    assert len(packed.tracks) == len(lay.tracks) and len(packed.pads) == len(lay.pads)
    # a plane layer drawn negative becomes solid copper, with a warning
    matrix = tmp_path / "job" / "matrix" / "matrix"
    text = matrix.read_text()
    k = text.index("NAME=B.CU")
    matrix.write_text(text[:k] + text[k:].replace("POLARITY=POSITIVE", "POLARITY=NEGATIVE", 1))
    plane = read_layout(str(tmp_path / "job"))
    assert any("drawn negative" in w for w in plane.warnings)
    assert [p.layer for p in plane.polygons if p.layer == "B.Cu"] == ["B.Cu"]
    assert not [t for t in plane.tracks if t.layer == "B.Cu"]
    with pytest.raises(ValueError):
        zipfile.ZipFile(tmp_path / "x.zip", "w").writestr("a.txt", "no job here")
        read_layout(str(tmp_path / "x.zip"))


def test_odb_pour_without_a_net_takes_it_from_its_pads():
    from fempcb.layout.odb import _adopt_nets
    lay = strip_board(20.0, 2.0)
    lay.polygons[0].net = ""
    _adopt_nets(lay)
    assert lay.polygons[0].net == "V" and "1 of them" in lay.warnings[-1]


def test_kicad_custom_pad_keeps_its_drawn_copper(tmp_path):
    text = open(os.path.join(DATA, "mini_v7.kicad_pcb")).read()
    old = '(pad "1" smd rect (at -0.8 0) (size 0.9 0.95) (layers "F.Cu" "F.Mask") (net 1 "VCC")'
    assert old in text
    new = ('(pad "1" smd custom (at -0.8 0) (size 0.9 0.95) (layers "F.Cu" "F.Mask") (net 1 "VCC") '
           '(options (clearance outline) (anchor rect)) (primitives (gr_poly (pts (xy -3 -0.4) (xy 0 -0.4) '
           '(xy 0 0.4) (xy -3 0.4)) (width 0) (fill yes)))')
    path = tmp_path / "custom.kicad_pcb"
    path.write_text(text.replace(old, new))
    lay, ref = read_layout(str(path)), read_layout(os.path.join(DATA, "mini_v7.kicad_pcb"))
    pad = lay.find_pads("R1.1")[0]
    assert pad.shape == "rect" and pad.w == pytest.approx(0.9e-3)                       # the anchor
    extra = [p for p in lay.polygons if p.net == "VCC" and len(p.points) == 4]
    assert len(lay.polygons) == len(ref.polygons) + 1 and extra
    assert np.ptp(extra[-1].points[:, 0]) == pytest.approx(3e-3)                       # the drawn 3 mm tab


def test_unfilled_zone_warning(tmp_path):
    text = open(os.path.join(DATA, "mini_v7.kicad_pcb")).read()
    a = text.index("    (filled_polygon")
    b = text.index("\n", a)
    path = tmp_path / "unfilled.kicad_pcb"
    path.write_text(text[:a] + text[b + 1:])
    lay = read_layout(str(path))
    assert any("not filled" in w for w in lay.warnings)


def test_delay_matching_counts_layer_speed_and_via_barrels():
    from fempcb.match import match_groups
    cu, er = 35e-6, 4.1
    lay = Layout("match")
    lay.stackup = [StackLayer("F.Cu", "copper", cu), StackLayer("d1", "dielectric", 0.11e-3, er, 0.02),
                   StackLayer("In1.Cu", "copper", cu), StackLayer("d2", "dielectric", 1.2e-3, er, 0.02),
                   StackLayer("In2.Cu", "copper", cu), StackLayer("d3", "dielectric", 0.11e-3, er, 0.02),
                   StackLayer("B.Cu", "copper", cu)]
    lay.outline = [rect(0, 0, 80, 20)]
    lay.polygons.append(Polygon("In1.Cu", "GND", rect(0, 0, 80, 20)))
    lay.polygons.append(Polygon("In2.Cu", "GND", rect(0, 0, 80, 20)))
    w = 0.2e-3
    lay.tracks.append(Track("F.Cu", "D0", 10 * MM, 5 * MM, 60 * MM, 5 * MM, w))
    lay.tracks.append(Track("F.Cu", "D1", 10 * MM, 10 * MM, 30 * MM, 10 * MM, w))
    lay.tracks.append(Track("B.Cu", "D1", 30 * MM, 10 * MM, 60 * MM, 10 * MM, w))
    lay.vias.append(Via("D1", 30 * MM, 10 * MM, 0.5e-3, 0.25e-3, ("F.Cu", "B.Cu")))
    lay.vias.append(Via("D1", 60 * MM, 10 * MM, 0.5e-3, 0.25e-3, ("F.Cu", "B.Cu")))      # test point: no layer change
    lay.tracks.append(Track("F.Cu", "D2", 10 * MM, 15 * MM, 55 * MM, 15 * MM, w))
    g = match_groups(lay, [{"name": "bus", "nets": "D?", "max_skew": 10e-12}])[0]
    by = {n.net: n for n in g.nets}
    eps = presets.microstrip(w, 0.11e-3, er, cu, 0.02).solve(refine=0.5).eps_eff
    c0 = 299792458.0
    assert by["D0"].delay == pytest.approx(50e-3 * np.sqrt(eps) / c0, rel=0.02)
    h = lay.layer_z()["B.Cu"] - lay.layer_z()["F.Cu"]
    assert by["D1"].vias == 1 and by["D1"].via_length == pytest.approx(h)
    assert by["D1"].delay - by["D0"].delay == pytest.approx(h * np.sqrt(er) / c0, rel=0.05)   # same track, one barrel
    assert g.nets[0].net == "D1" and g.nets[-1].net == "D2"
    assert by["D2"].add_length == pytest.approx(5e-3 + h * np.sqrt(er / eps), rel=0.03)
    assert g.spread > g.max_skew
    proj = {"board": "x", "timing": [{"name": "bus", "nets": "D?", "max_skew_ps": 10}]}
    r = run_project(proj, layout=lay)
    c = [c for c in r.checks if c.group == "timing"][0]
    assert c.status == "fail" and "D2" in c.detail and c.at is not None
    assert r.to_dict()["timing"][0]["nets"][0]["net"] == "D1"
    assert "Delay matching" in html_report(r)


def test_eye_of_ideal_and_single_pole_channels():
    from fempcb.eye import eye_diagram
    e = eye_diagram(lambda f: np.exp(-2j * np.pi * f * 3.3e-9), 1e9, rise_time=0.1e-9)
    assert e.height == pytest.approx(1.0, abs=1e-3) and e.width == pytest.approx(1.0, abs=0.02)
    assert e.delay == pytest.approx(3.3e-9, abs=0.04e-9)
    for tau in (0.2e-9, 0.4e-9, 0.7e-9):                    # RC low-pass: worst case is 1 - 2 exp(-T / tau)
        e = eye_diagram(lambda f: 1 / (1 + 2j * np.pi * f * tau), 1e9, rise_time=0.01e-9)
        assert e.height == pytest.approx(1 - 2 * np.exp(-1e-9 / tau), abs=0.02)
        assert 0.5 < e.width <= 1.0
    shut = eye_diagram(lambda f: 1 / (1 + 2j * np.pi * f * 3e-9), 1e9)
    assert shut.height < 0 and shut.width == 0.0


def test_eye_of_a_routed_net_in_a_project(tmp_path):
    from fempcb.cli import main as cli
    r = run_project(os.path.join(os.path.dirname(__file__), "..", "examples", "demo", "demo.fempcb.json"))
    eyes = {c.name: c for c in r.checks if "eye height" in c.name}
    assert len(eyes) == 2 and all(c.status == "pass" and 90 < c.value <= 100.5 for c in eyes.values())
    d = r.to_dict()
    assert d["channels"][0]["eye"]["height_percent"] > 90 and d["timing"][0]["spread_ps"] < 5
    html = html_report(r)
    assert "eye diagram" in html and "Delay matching" in html
    png = tmp_path / "eye.png"
    board = os.path.join(os.path.dirname(__file__), "..", "examples", "demo", "demo_board.hyp")
    assert cli(["netsp", board, "--net", "CLK", "--from", "U2.6", "--to", "U3.3", "--bitrate", "20",
                "--eye", str(png)]) == 0
    assert png.stat().st_size > 5000
    assert cli(["match", board, "--nets", "USB_*", "--max-skew", "5"]) == 0


_GBR_TOP = """%TF.GenerationSoftware,test*%
%TF.FileFunction,Copper,L1,Top*%
%FSLAX46Y46*%
%MOMM*%
%LPD*%
G01*
%AMRoundRect*
0 Rectangle with rounded corners*
4,1,4,$2,$3,$4,$5,$6,$7,$8,$9,$2,$3,0*
1,1,$1+$1,$2,$3*
1,1,$1+$1,$4,$5*
1,1,$1+$1,$6,$7*
1,1,$1+$1,$8,$9*
20,1,$1+$1,$2,$3,$4,$5,0*
20,1,$1+$1,$4,$5,$6,$7,0*
20,1,$1+$1,$6,$7,$8,$9,0*
20,1,$1+$1,$8,$9,$2,$3,0*%
%TA.AperFunction,SMDPad,CuDef*%
%ADD10RoundRect,0.100000X0.400000X-0.300000X0.400000X0.300000X-0.400000X0.300000X-0.400000X-0.300000X0*%
%TD*%
%TA.AperFunction,ComponentPad*%
%ADD11C,1.600000*%
%TD*%
%TA.AperFunction,ViaPad*%
%ADD12C,0.600000*%
%TD*%
%TA.AperFunction,Conductor*%
%ADD13C,0.250000*%
%TD*%
D10*
%TO.P,U1,1*%
%TO.N,VCC*%
X5000000Y-5000000D03*
%TO.P,U1,2*%
%TO.N,GND*%
X7000000Y-5000000D03*
%TD*%
D11*
%TO.P,J1,1*%
%TO.N,VCC*%
X20000000Y-5000000D03*
%TD*%
D12*
%TO.N,GND*%
X7000000Y-8000000D03*
%TD*%
D13*
%TO.N,VCC*%
X5000000Y-5000000D02*
X20000000Y-5000000D01*
%TO.N,GND*%
X7000000Y-5000000D02*
X7000000Y-8000000D01*
%TD*%
%TO.N,SIG*%
G75*
X10000000Y-12000000D02*
G03*
X12000000Y-10000000I0J2000000D01*
G01*
%TD*%
%TO.N,VCC*%
G36*
X22000000Y-2000000D02*
X28000000Y-2000000D01*
X28000000Y-8000000D01*
X22000000Y-8000000D01*
X22000000Y-2000000D01*
G37*
%TD*%
%LPC*%
D12*
X25000000Y-5000000D03*
%LPD*%
M02*
"""
_GBR_BOT = """%TF.FileFunction,Copper,L2,Bot*%
%FSLAX46Y46*%
%MOMM*%
%LPD*%
%TA.AperFunction,ComponentPad*%
%ADD11C,1.600000*%
%TD*%
%TA.AperFunction,ViaPad*%
%ADD12C,0.600000*%
%TD*%
D11*
%TO.P,J1,1*%
%TO.N,VCC*%
X20000000Y-5000000D03*
%TD*%
D12*
%TO.N,GND*%
X7000000Y-8000000D03*
%TD*%
%TO.N,GND*%
G36*
X0Y0D02*
G01*
X30000000Y0D01*
X30000000Y-15000000D01*
X0Y-15000000D01*
X0Y0D01*
G37*
%TD*%
M02*
"""
_GBR_EDGE = """%TF.FileFunction,Profile,NP*%
%FSLAX46Y46*%
%MOMM*%
%ADD10C,0.100000*%
D10*
X14000000Y-12000000D02*
X16000000Y-12000000D01*
X16000000Y-13000000D01*
X14000000Y-13000000D01*
X14000000Y-12000000D01*
X0Y0D02*
X30000000Y0D01*
X30000000Y-15000000D01*
X0Y-15000000D01*
X0Y0D01*
M02*
"""
_DRL = """M48
; #@! TF.FileFunction,Plated,1,2,PTH
FMAT,2
METRIC
T1C0.300
T2C1.000
%
G90
G05
T1
X7.0Y-8.0
T2
X20.0Y-5.0
M30
"""


def _gerber_set(folder, nets=True):
    job = {"GeneralSpecs": {"BoardThickness": 1.0},
           "FilesAttributes": [{"Path": "b-F_Cu.gtl"}, {"Path": "b-B_Cu.gbl"}, {"Path": "b-Edge_Cuts.gm1"}],
           "MaterialStackup": [{"Type": "Copper", "Thickness": 0.035, "Name": "F.Cu"},
                               {"Type": "Dielectric", "Thickness": 0.93, "Material": "FR4", "DielectricConstant": 4.5,
                                "LossTangent": 0.018},
                               {"Type": "Copper", "Thickness": 0.035, "Name": "B.Cu"}]}
    top = _GBR_TOP if nets else "\n".join(l for l in _GBR_TOP.splitlines() if not l.startswith("%TO.N"))
    bot = _GBR_BOT if nets else "\n".join(l for l in _GBR_BOT.splitlines() if not l.startswith("%TO.N"))
    for name, text in (("b-F_Cu.gtl", top), ("b-B_Cu.gbl", bot), ("b-Edge_Cuts.gm1", _GBR_EDGE),
                       ("b.drl", _DRL), ("b-job.gbrjob", json.dumps(job))):
        with open(os.path.join(folder, name), "w") as fh:
            fh.write(text)


def test_gerber_x2_set_is_read_as_a_board(tmp_path):
    import zipfile
    d = tmp_path / "gbr"
    d.mkdir()
    _gerber_set(str(d))
    lay = read_layout(str(d))
    assert lay.source == "gerber" and lay.copper_layers == ["F.Cu", "B.Cu"]
    assert lay.nets == ["GND", "SIG", "VCC"]
    diel = [l for l in lay.stackup if l.kind == "dielectric"][0]
    assert diel.thickness == pytest.approx(0.93e-3) and diel.eps_r == 4.5 and diel.tand == 0.018
    assert lay.bbox == pytest.approx((0.0, -15e-3, 30e-3, 0.0))
    assert len(lay.outline) == 2 and np.ptp(lay.outline[0][:, 0]) == pytest.approx(30e-3)   # edge before the slot
    u1 = lay.find_pads("U1.1")[0]
    assert u1.net == "VCC" and u1.shape == "polygon" and u1.layers == ["F.Cu"]
    assert (u1.w, u1.h) == pytest.approx((1.0e-3, 0.8e-3), rel=1e-3)      # 0.8 x 0.6 body plus the 0.1 radius
    j1 = lay.find_pads("J1.1")[0]
    assert j1.layers == ["F.Cu", "B.Cu"] and j1.drill == pytest.approx(1.0e-3) and j1.shape == "circle"
    assert len(lay.vias) == 1
    v = lay.vias[0]
    assert v.net == "GND" and v.drill == pytest.approx(0.3e-3) and v.layers == ("F.Cu", "B.Cu")
    straight = [t for t in lay.tracks if t.net == "VCC"]
    assert len(straight) == 1 and straight[0].length == pytest.approx(15e-3) and straight[0].width == 0.25e-3
    arc = [t for t in lay.tracks if t.net == "SIG"]                       # a quarter circle of 2 mm radius
    assert sum(t.length for t in arc) == pytest.approx(np.pi * 1e-3, rel=0.01)
    assert {(p.layer, p.net, len(p.points)) for p in lay.polygons} == {("F.Cu", "VCC", 4), ("B.Cu", "GND", 4)}
    assert set(lay.components) == {"U1", "J1"} and lay.components["U1"].side == "top"
    assert any("clear-polarity" in w for w in lay.warnings)
    # the same set as a zip, through its job file, and through one of its files
    z = tmp_path / "set.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for n in os.listdir(d):
            zf.write(d / n, n)
    for other in (str(z), str(d / "b-job.gbrjob"), str(d / "b-F_Cu.gtl")):
        o = read_layout(other)
        assert (o.nets, len(o.tracks), len(o.pads), len(o.vias)) == (lay.nets, len(lay.tracks), len(lay.pads), 1)
    # and the board is solvable: 1 A from the connector to U1 along the 0.25 mm track
    r = DCAnalysis(lay, "VCC", pitch=0.1e-3)
    r.add_source("J1.1", 5.0)
    r.add_sink("U1.1", 1.0)
    res = r.solve()
    expect = 15e-3 / (5.8e7 * 0.25e-3 * 35e-6)                             # ohms of the track alone
    assert res.v_max - res.worst_sink[1] == pytest.approx(expect, rel=0.15)


def test_gerber_without_net_attributes_is_refused(tmp_path):
    _gerber_set(str(tmp_path), nets=False)
    with pytest.raises(ValueError, match="net attributes"):
        read_layout(str(tmp_path))


def test_clearance_between_nets_against_ipc2221():
    from fempcb.clearance import check_clearance, ipc2221_spacing
    assert ipc2221_spacing(12) == pytest.approx(0.05e-3) and ipc2221_spacing(48, "B2") == pytest.approx(0.6e-3)
    assert ipc2221_spacing(400, "B4") == pytest.approx(0.8e-3) and ipc2221_spacing(400, "B1") == pytest.approx(0.25e-3)
    assert ipc2221_spacing(1000, "B2") == pytest.approx(5.0e-3)                 # 2.5 mm + 0.005 mm/V over 500 V
    lay = Layout("hv")
    lay.default_stackup(["F.Cu", "In1.Cu", "B.Cu"])
    lay.outline = [rect(0, 0, 40, 20)]
    lay.tracks.append(Track("F.Cu", "HV", 5 * MM, 5 * MM, 35 * MM, 5 * MM, 0.5e-3))
    lay.tracks.append(Track("F.Cu", "LV", 5 * MM, 5.9 * MM, 35 * MM, 5.9 * MM, 0.3e-3))      # 0.5 mm edge to edge
    lay.tracks.append(Track("In1.Cu", "HV", 5 * MM, 10 * MM, 35 * MM, 10 * MM, 0.5e-3))
    lay.polygons.append(Polygon("In1.Cu", "GND", rect(0, 10.55, 40, 20)))                    # 0.3 mm from the track
    lay.pads.append(Pad("SIG", ["F.Cu"], 20 * MM, 3.9 * MM, "circle", 0.6e-3, 0.6e-3))       # 0.55 mm below HV
    r = check_clearance(lay, {"HV": 400.0}, others=0.0)
    by = {(s.net_a, s.net_b): s for s in r.spacings}
    lv = by[("HV", "LV")]
    assert lv.layer == "F.Cu" and lv.distance == pytest.approx(0.5e-3, abs=0.01e-3) and lv.required == pytest.approx(0.8e-3)
    gnd = by[("GND", "HV")]
    assert gnd.layer == "In1.Cu" and gnd.distance == pytest.approx(0.3e-3, abs=0.01e-3) and gnd.margin > 0   # B1: 0.25
    assert by[("HV", "SIG")].distance == pytest.approx(0.55e-3, abs=0.01e-3)
    assert ("LV", "SIG") not in by                                              # both at the same voltage
    assert check_clearance(lay, {"HV": 400.0}).spacings == []                   # nothing else named
    bare = check_clearance(lay, {"HV": 400.0, "LV": 0.0}, outer="uncoated").spacings[0]
    assert bare.required == pytest.approx(2.5e-3)
    res = run_project({"board": "x", "clearance": {"voltages": {"HV": 400}, "others_v": 0}}, layout=lay)
    st = {c.name: c for c in res.checks if c.group == "clearance"}
    assert st["HV to LV (400 V)"].status == "fail" and st["HV to LV (400 V)"].at is not None
    assert st["GND to HV (400 V)"].status == "pass"
    assert res.to_dict()["clearance"][0]["required_mm"] == pytest.approx(0.8)
    assert "IPC-2221B" in html_report(res)


def test_return_vias_at_layer_changes():
    from fempcb.returnvia import return_vias
    cu = 35e-6
    lay = Layout("rv")
    lay.stackup = [StackLayer("F.Cu", "copper", cu), StackLayer("d1", "dielectric", 0.1e-3),
                   StackLayer("In1.Cu", "copper", cu), StackLayer("d2", "dielectric", 1.0e-3),
                   StackLayer("In2.Cu", "copper", cu), StackLayer("d3", "dielectric", 0.1e-3),
                   StackLayer("B.Cu", "copper", cu)]
    lay.outline = [rect(0, 0, 60, 30)]
    lay.polygons.append(Polygon("In1.Cu", "GND", rect(0, 0, 60, 30)))
    lay.polygons.append(Polygon("In2.Cu", "GND", rect(0, 0, 30, 30)))          # left half ground
    lay.polygons.append(Polygon("In2.Cu", "+3V3", rect(30.5, 0, 60, 30)))      # right half supply
    for net, x in (("A", 10), ("B", 20), ("C", 45)):                           # top to bottom through a via
        lay.tracks.append(Track("F.Cu", net, x * MM, 5 * MM, x * MM, 15 * MM, 0.2e-3))
        lay.tracks.append(Track("B.Cu", net, x * MM, 15 * MM, x * MM, 25 * MM, 0.2e-3))
        lay.vias.append(Via(net, x * MM, 15 * MM, 0.5e-3, 0.25e-3, ("F.Cu", "B.Cu")))
    lay.tracks.append(Track("F.Cu", "D", 5 * MM, 5 * MM, 5 * MM, 25 * MM, 0.2e-3))   # stays on its layer
    lay.vias.append(Via("GND", 11 * MM, 15 * MM, 0.5e-3, 0.25e-3, ("F.Cu", "B.Cu")))  # 1 mm from A, 9 mm from B
    r = return_vias(lay)
    assert r.checked == 3 and r.same_plane == 0
    by = {v.net: v for v in r.vias}
    assert by["A"].kind == "stitch" and by["A"].distance == pytest.approx(1e-3)
    assert (by["A"].plane_a, by["A"].plane_b, by["A"].net_a) == ("In1.Cu", "In2.Cu", "GND")
    assert by["B"].distance == pytest.approx(9e-3)
    assert by["C"].kind == "split" and {by["C"].net_a, by["C"].net_b} == {"GND", "+3V3"}
    res = run_project({"board": "x", "return_vias": {"nets": ["A", "B", "C"], "max_distance_mm": 3}}, layout=lay)
    st = {c.name: c for c in res.checks if c.group == "return vias"}
    assert st["A: nearest GND via at a layer change"].status == "pass"
    assert st["B: nearest GND via at a layer change"].status == "fail"
    assert st["layer changes onto a plane of another net"].value == 1
    assert len(res.to_dict()["return_vias"]) == 3 and "Return path at signal vias" in html_report(res)
    lay.vias.pop()                                                             # no ground via left at all
    assert return_vias(lay, ["A"]).vias[0].distance is None


def test_project_stackup_override_and_set(tmp_path, capsys):
    from fempcb.project import apply_stackup
    demo = os.path.join(os.path.dirname(__file__), "..", "examples", "demo")
    lay = read_layout(os.path.join(demo, "demo_board.hyp"))
    z0 = ImpedanceScan(lay, nets="CLK").run().nets["CLK"].z_mean
    apply_stackup(lay, {"eps_r": 3.0, "copper_um": {"F.Cu": 18}, "board_thickness_mm": 1.0})
    assert lay.thickness == pytest.approx(1.0e-3) and lay.layer("F.Cu").thickness == pytest.approx(18e-6)
    assert all(l.eps_r == 3.0 for l in lay.stackup if l.kind == "dielectric")
    full = [{"copper_um": 35}, {"dielectric_um": 200, "eps_r": 4.1}, {"copper_um": 35},
            {"dielectric_um": 1000, "eps_r": 4.5}, {"copper_um": 35}, {"dielectric_um": 200, "eps_r": 4.1},
            {"copper_um": 35}]
    apply_stackup(lay, full)
    assert lay.copper_layers == ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"] and lay.thickness == pytest.approx(1.54e-3)
    assert ImpedanceScan(lay, nets="CLK").run().nets["CLK"].z_mean > 1.2 * z0      # twice the height above the plane
    with pytest.raises(ValueError, match="copper layers"):
        apply_stackup(lay, full[:5])
    # through a project, with a value changed from the command line
    with open(os.path.join(demo, "demo.fempcb.json")) as fh:
        proj = json.load(fh)
    proj = {"board": os.path.join(os.path.abspath(demo), "demo_board.hyp"), "stackup": full,
            "impedance": {"targets": [{"nets": "CLK", "z0": 50.0, "tolerance_percent": 10}]}}
    pj = tmp_path / "p.json"
    pj.write_text(json.dumps(proj))
    assert main(["run", str(pj), "--no-report"]) == 1                             # 200 um prepreg: far off 50 ohm
    assert "CLK, target 50 ohm" in capsys.readouterr().out
    assert main(["run", str(pj), "--no-report", "--set", "stackup.1.dielectric_um=110",
                 "--set", "impedance.targets.0.tolerance_percent=15"]) in (0, 1)
    out = capsys.readouterr().out
    assert "limit 15 % off" in out


def test_air_speed_that_would_cool_a_hot_board():
    demo = os.path.join(os.path.dirname(__file__), "..", "examples", "demo")
    with open(os.path.join(demo, "demo.fempcb.json")) as fh:
        proj = json.load(fh)
    proj = {"board": os.path.join(os.path.abspath(demo), "demo_board.hyp"), "limits": proj["limits"],
            "thermal": dict(proj["thermal"], transient_s=None)}
    for c in proj["thermal"]["components"]:
        c["power_w"] *= 1.6                                   # too hot in still air
    r = run_project(proj)
    bad = [c for c in r.checks if c.group == "thermal" and c.status == "fail"]
    assert bad and r.cooling in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0) and "m/s of air" in bad[0].detail
    again = run_project(dict(proj, thermal=dict(proj["thermal"], airflow_m_s=r.cooling, suggest=False)))
    assert not [c for c in again.checks if c.group == "thermal" and c.status == "fail"]
    if r.cooling > 0.5:                                       # and the step below it is not enough
        slower = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0]
        less = run_project(dict(proj, thermal=dict(proj["thermal"], suggest=False,
                                                   airflow_m_s=slower[slower.index(r.cooling) - 1])))
        assert [c for c in less.checks if c.group == "thermal" and c.status == "fail"]


def test_capacitor_loop_inductance_from_its_mounting():
    from fempcb.planepair import mount_inductance
    cu = 35e-6
    lay = Layout("mount")
    lay.stackup = [StackLayer("F.Cu", "copper", cu), StackLayer("d1", "dielectric", 0.1e-3),
                   StackLayer("In1.Cu", "copper", cu), StackLayer("d2", "dielectric", 0.1e-3),
                   StackLayer("In2.Cu", "copper", cu), StackLayer("d3", "dielectric", 1.2e-3),
                   StackLayer("B.Cu", "copper", cu)]
    lay.outline = [rect(0, 0, 40, 30)]
    lay.polygons.append(Polygon("In1.Cu", "GND", rect(0, 0, 40, 30)))
    lay.polygons.append(Polygon("In2.Cu", "VDD", rect(0, 0, 40, 30)))

    def cap(ref, x, y, value, via_dx):
        c = Component(ref, value, "", x * MM, y * MM, 0.0, "top", ((x - 1) * MM, (y - .5) * MM, (x + 1) * MM, (y + .5) * MM))
        for num, net, dx in (("1", "VDD", -0.5), ("2", "GND", 0.5)):
            p = Pad(net, ["F.Cu"], (x + dx) * MM, y * MM, "rect", 0.5 * MM, 0.6 * MM, 0.0, 0.0, ref, num)
            c.pads.append(p)
            lay.pads.append(p)
            lay.vias.append(Via(net, (x + dx + np.sign(dx) * via_dx) * MM, y * MM, 0.45e-3, 0.2e-3, ("F.Cu", "B.Cu")))
        lay.components[ref] = c
        return c
    near = cap("C1", 10, 10, "100n", 0.0)                     # vias in the pads
    far = cap("C2", 20, 10, "100n", 2.0)                      # vias 2 mm out on each side
    z = lay.layer_z()
    h1 = z["In1.Cu"] - z["F.Cu"]
    l1, how = mount_inductance(lay, near.pads[0], near.pads[1], "In2.Cu", "In1.Cu", "In1.Cu")
    mu0 = 4e-7 * np.pi
    body = mu0 * (h1 + 0.15e-3) * 1e-3 / 0.6e-3
    vias = mu0 * h1 / np.pi * np.arccosh(1e-3 / 0.225e-3)     # two barrels 1 mm apart down to the nearer plane
    assert l1 == pytest.approx(body + vias, rel=1e-6) and "body" in how and "vias 1.0 mm apart" in how
    l2, how2 = mount_inductance(lay, far.pads[0], far.pads[1], "In2.Cu", "In1.Cu", "In1.Cu")
    assert l2 > 1.8 * l1 and "to the VDD via" in how2
    cav = plane_pair(lay, "VDD", "GND")
    by = {c.name: c for c in cav.decaps}
    assert by["C1"].esl == pytest.approx(l1) and by["C2"].esl == pytest.approx(l2) and 0.3e-9 < l1 < 0.8e-9
    fixed = plane_pair(lay, "VDD", "GND", default_esl=0.8e-9)
    assert {c.esl for c in fixed.decaps} == {0.8e-9}
    lay.vias = [v for v in lay.vias if not (v.net == "GND" and abs(v.x - 10.5 * MM) < 1e-6)]
    lay.vias = [v for v in lay.vias if v.net != "GND"]        # no ground via anywhere
    loose = plane_pair(lay, "VDD", "GND")
    assert loose.decaps[0].esl == 3e-9 and any("no via to its plane" in w for w in loose.warnings)


def test_gerber_as_other_tools_write_it():
    from fempcb.layout.gerber import _Gerber, _drill_hits
    # several commands in one block, inch, modal operation codes
    g = _Gerber("a", "%FSLAX24Y24*MOIN*%\n%ADD10C,0.01*ADD11C,0.05*%\n%TO.N,A*%\nD10*\nX0Y0D02*\nX10000Y0D01*\n"
                     "X10000Y10000*\nD11*\nX20000Y0D03*\nX30000Y0*\nX40000Y0*\nM02*\n")
    assert [round(float(np.hypot(c - a, d - b)) * 1e3, 3) for _, a, b, c, d, _ in g.tracks] == [25.4, 25.4]
    assert g.tracks[0][5] == pytest.approx(0.254e-3) and len(g.flashes) == 3
    assert g.apertures[11]["w"] == pytest.approx(1.27e-3)
    # trailing zeros left out; a comment with a percent sign; a net name with an escape and one that holds G4
    g = _Gerber("b", "%FSTAX24Y24*%\n%MOIN*%\nG04 50% done*\n%ADD10C,0.01*%\n%TO.N,SIG4_\\u00DC*%\nD10*\n"
                     "X0Y0D02*\nX01Y0D01*\nM02*\n")
    assert len(g.tracks) == 1 and g.tracks[0][0] == "SIG4_\u00dc"
    assert g.tracks[0][3] == pytest.approx(25.4e-3)             # "01" in a 2.4 format is 01.0000 inch
    # single-quadrant arc: a quarter circle, not three quarters
    g = _Gerber("c", "%FSLAX24Y24*%\n%MOIN*%\n%ADD10C,0.01*%\nD10*\nG74*\nX0Y0D02*\n"
                     "G02X20000Y0I10000J10000D01*\nM02*\n")
    length = sum(float(np.hypot(c - a, d - b)) for _, a, b, c, d, _ in g.tracks)
    assert length == pytest.approx(np.pi / 2 * np.sqrt(2) * 25.4e-3, rel=0.02)
    # Excellon: zeros kept in front, format given, tool selection with feed, plating per tool, slot, repeat, routing
    hits = _drill_hits("M48\nINCH,LZ\nT01C0.0118\nT02C0.0315\n%\nT01\nX0125Y02\nT02F100S50\nX02Y02\nM30\n")
    assert hits[0][:2] == pytest.approx((31.75e-3, 50.8e-3)) and hits[1][2] == pytest.approx(0.8e-3, rel=1e-3)
    hits = _drill_hits("M48\n;FILE_FORMAT=2:5\nINCH,TZ\nT1C0.012\n%\nT1\nX0100000Y0\nM30\n")
    assert hits[0][0] == pytest.approx(25.4e-3)
    hits = _drill_hits("M48\nMETRIC,LZ,000.00\nT1C0.3\n%\nT1\nX01250Y00100\nM30\n")
    assert hits[0][:2] == pytest.approx((12.5e-3, 1.0e-3))
    mixed = _drill_hits("M48\n; #@! TF.FileFunction,MixedPlating,1,2\nMETRIC\n; #@! TA.AperFunction,Plated,PTH,ViaDrill\n"
                        "T1C0.300\n; #@! TA.AperFunction,NonPlated,NPTH,ComponentDrill\nT2C3.000\n%\nT1\nX1.0Y1.0\n"
                        "R2X1.0\nT2\nX9.0Y9.0\nX20.0Y5.0G85X22.0Y5.0\nG00X30.0Y30.0\nM15\nG01X32.0Y30.0\nM30\n")
    assert [h[3] for h in mixed] == [True, True, True, False, False, False]
    assert [round(h[0] * 1e3, 1) for h in mixed] == [1.0, 2.0, 3.0, 9.0, 20.0, 22.0]


def test_review_cases_of_matching_return_vias_and_set(tmp_path, capsys):
    from fempcb.match import match_groups
    from fempcb.returnvia import return_vias
    lay = Layout("r")
    lay.stackup = [StackLayer("F.Cu", "copper", 35e-6), StackLayer("d1", "dielectric", 0.1e-3),
                   StackLayer("In1.Cu", "copper", 35e-6), StackLayer("d2", "dielectric", 1.0e-3),
                   StackLayer("In2.Cu", "copper", 35e-6), StackLayer("d3", "dielectric", 0.1e-3),
                   StackLayer("B.Cu", "copper", 35e-6)]
    lay.outline = [rect(0, 0, 60, 30)]
    lay.polygons.append(Polygon("In1.Cu", "GND", rect(0, 0, 60, 30)))
    lay.polygons.append(Polygon("In2.Cu", "GND", rect(0, 0, 60, 30)))
    lay.tracks.append(Track("F.Cu", "D[0]", 5 * MM, 5 * MM, 15 * MM, 5 * MM, 0.2e-3))
    for k in range(100):                                      # 15 mm more in 0.15 mm pieces
        lay.tracks.append(Track("F.Cu", "D[0]", (15 + 0.15 * k) * MM, 5 * MM, (15.15 + 0.15 * k) * MM, 5 * MM, 0.2e-3))
    lay.tracks.append(Track("F.Cu", "D[1]", 5 * MM, 8 * MM, 30 * MM, 8 * MM, 0.2e-3))
    g = match_groups(lay, [{"nets": ["D[0]", "D[1]"]}])[0]
    assert [n.net for n in g.nets] == ["D[1]", "D[0]"] or [n.net for n in g.nets] == ["D[0]", "D[1]"]
    assert {round(n.length * 1e3, 2) for n in g.nets} == {25.0}
    assert g.spread < 1e-13
    assert match_groups(lay, [{"nets": "NOPE*"}])[0].warnings == ["no net matched"]
    # a via in the middle of the top track, the bottom track ending on it
    lay.tracks.append(Track("F.Cu", "S", 5 * MM, 20 * MM, 40 * MM, 20 * MM, 0.2e-3))
    lay.tracks.append(Track("B.Cu", "S", 20 * MM, 20 * MM, 20 * MM, 28 * MM, 0.2e-3))
    lay.vias.append(Via("S", 20 * MM, 20 * MM, 0.5e-3, 0.25e-3, ("F.Cu", "B.Cu")))
    r = return_vias(lay, ["S"])
    assert r.checked == 1 and r.vias[0].kind == "stitch" and r.vias[0].distance is None
    assert match_groups(lay, [{"nets": "S"}])[0].nets[0].vias == 1
    # --set: a net name with a dot in it
    demo = os.path.join(os.path.dirname(__file__), "..", "examples", "demo")
    pj = tmp_path / "p.json"
    pj.write_text(json.dumps({"board": os.path.join(os.path.abspath(demo), "demo_board.hyp"),
                              "clearance": {"voltages": {"+5V": 5}, "others_v": 0}}))
    assert main(["run", str(pj), "--no-report", "--set", "clearance.voltages.+3V3=60",
                 "--set", "clearance.voltages.X.Y=3", "--set", "clearance.min_mm=0.2"]) in (0, 1)
    out = capsys.readouterr().out
    assert "(60 V)" in out and "no net matches 'X.Y'" in out
    assert main(["run", str(pj), "--no-report", "--set", "clearance.others_v.x=1"]) not in (0, 1)
    assert "inside a plain value" in capsys.readouterr().err
    one = Layout("single")
    one.default_stackup(["F.Cu"])
    assert one.thickness == pytest.approx(1.6e-3)


# ---- constructs of other tools' exports (found by review, no real sample at hand)
_IPC = """<?xml version="1.0"?><IPC-2581 revision="B" xmlns="http://webstds.ipc.org/2581">
<Content><DictionaryStandard units="MILLIMETER">
<EntryStandard id="R"><RectCenter width="1.0" height="0.5"/></EntryStandard></DictionaryStandard></Content>
<Ecad name="d"><CadHeader units="MILLIMETER"/><CadData>
<Layer name="TOP" layerFunction="CONDUCTOR" side="TOP"/><Layer name="D1" layerFunction="DIELCORE"/>
<Layer name="BOTTOM" layerFunction="CONDUCTOR" side="BOTTOM"/>
<Stackup name="s">%s</Stackup>
<Step name="b">%s</Step></CadData></Ecad></IPC-2581>"""
_IPC_STACK = """<StackupGroup name="g"><StackupLayer layerOrGroupRef="TOP" thickness="0.035" sequence="1"/>
<StackupLayer layerOrGroupRef="D1" thickness="1.5" sequence="2"/>
<StackupLayer layerOrGroupRef="BOTTOM" thickness="0.035" sequence="3"/></StackupGroup>"""


def _ipc(tmp_path, step, stack=_IPC_STACK):
    from fempcb.layout import read_layout
    p = tmp_path / "b.xml"
    p.write_text(_IPC % (stack, step))
    return read_layout(str(p))


def test_ipc2581_pads_of_one_pin_negative_sets_and_no_net(tmp_path):
    pad = '<Pad><Location x="%g" y="5"/><StandardPrimitiveRef id="R"/><PinRef componentRef="U1" pin="9"/></Pad>'
    lay = _ipc(tmp_path, '<LayerFeature layerRef="TOP"><Set net="GND">' + pad % 4 + pad % 6 + '</Set>'
               '<Set net="GND" polarity="NEGATIVE"><Features><Location x="5" y="5"/><Circle diameter="2"/></Features></Set>'
               '<Set net="No Net"><Pad><Location x="1" y="1"/><RectCenter width="1.2" height="0.4"/></Pad></Set>'
               '</LayerFeature><LayerFeature layerRef="BOTTOM"><Set net="GND">' + pad % 4 + '</Set></LayerFeature>')
    u9 = [p for p in lay.pads if p.name == "U1.9"]
    assert sorted(round(p.x * 1e3) for p in u9) == [4, 6]            # both pads of the pin, not the first only
    assert sorted(len(p.layers) for p in u9) == [1, 2]               # the same place on two layers is one pad
    assert len(lay.pads) == 3 and lay.nets == ["GND"]                # the clearance is not copper, "No Net" no net
    loose = next(p for p in lay.pads if not p.net)
    assert (loose.shape, round(loose.w * 1e3, 3), round(loose.h * 1e3, 3)) == ("rect", 1.2, 0.4)
    assert any("negative" in w for w in lay.warnings)


def test_ipc2581_net_from_logical_net_and_micron_dictionary(tmp_path):
    from fempcb.layout import read_layout
    xml = (_IPC % (_IPC_STACK, '<LayerFeature layerRef="TOP"><Set><Pad><Location x="4" y="5"/>'
                   '<StandardPrimitiveRef id="R"/><PinRef componentRef="U1" pin="1"/></Pad></Set>'
                   '<Set net="A"><Features><UserPrimitiveRef id="L"/></Features></Set></LayerFeature>'))
    xml = xml.replace("<Ecad", '<LogicalNet name="VDD"><PinRef componentRef="U1" pin="1"/></LogicalNet><Ecad') \
             .replace("</Content>", '<DictionaryUser units="MICRON"><EntryUser id="L"><Line startX="0" startY="0" '
                      'endX="1000" endY="0"><LineDesc lineEnd="ROUND" lineWidth="200"/></Line></EntryUser>'
                      '</DictionaryUser></Content>')
    p = tmp_path / "b.xml"
    p.write_text(xml)
    lay = read_layout(str(p))
    assert lay.pads[0].net == "VDD"
    assert abs(lay.tracks[0].width - 0.2e-3) < 1e-9 and abs(lay.tracks[0].length - 1e-3) < 1e-9


def test_altium_outline_arcs_plane_layers_and_bad_stack():
    from fempcb.layout.altium import _Builder
    V = [(100, 0, 0), (900, 0, 1, 900, 100, 270, 360), (1000, 100, 0), (1000, 500, 1, 900, 500, 0, 90),
         (900, 600, 0), (100, 600, 1, 100, 500, 90, 180), (0, 500, 0), (0, 100, 1, 100, 100, 180, 270)]
    p = {}
    for i, v in enumerate(V):
        p.update({f"VX{i}": f"{v[0]}mil", f"VY{i}": f"{v[1]}mil", f"KIND{i}": str(v[2])})
        if v[2]:
            p.update({f"CX{i}": f"{v[3]}mil", f"CY{i}": f"{v[4]}mil", f"R{i}": "100mil", f"SA{i}": str(v[5]),
                      f"EA{i}": str(v[6])})
    pts = _Builder._vertices(p) / 25.4e-6
    x, y = pts[:, 0], pts[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    step = np.hypot(*(pts - np.roll(pts, 1, 0)).T)
    assert abs(area - (600000 - (4 - np.pi) * 1e4)) < 200 and step.min() > 5 and len(pts) == len({tuple(q) for q in pts.round(3)})

    b = _Builder("x")
    b.board({"LAYER1NAME": "Top", "LAYER1NEXT": "39", "LAYER39NAME": "Plane", "LAYER39NEXT": "40",
             "LAYER40NAME": "Split", "LAYER40NEXT": "32", "LAYER32NAME": "Bottom", "LAYER32NEXT": "1",
             "PLANE1NETNAME": "GND", "PLANE2NETNAME": "(Multiple Nets)"})
    assert [l.name for l in b.lay.stackup if l.kind == "copper"] == ["Top", "Plane", "Split", "Bottom"]   # the loop ends
    b.track(39, -1, 0, 0, 1e-3, 0, 1e-4)             # a split line drawn on the plane is not a conductor
    b.via(-1, 0, 0, 6e-4, 3e-4, 2, 3)                # layers that are not in the stack
    lay = b.finish()
    assert not lay.tracks and lay.vias[0].layers == ("Top", "Bottom")
    assert set(b.plane_net.values()) == {"GND"} and sum("plane" in w for w in lay.warnings) == 2


def _odb_job(tmp_path, files, steps=("pcb",)):
    m = "".join(f"STEP {{\n   COL={i + 1}\n   NAME={s.upper()}\n}}\n\n" for i, s in enumerate(steps))
    for i, (name, typ) in enumerate((("comp_+_top", "COMPONENT"), ("top", "SIGNAL"), ("bottom", "SIGNAL"))):
        m += f"LAYER {{\n   ROW={i + 1}\n   CONTEXT=BOARD\n   TYPE={typ}\n   NAME={name.upper()}\n   POLARITY=POSITIVE\n}}\n\n"
    files = {"matrix/matrix": m, "misc/info": "JOB_NAME=x\nUNITS=MM\n", **files}
    for rel, txt in files.items():
        f = tmp_path / "job" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(txt)
    return str(tmp_path / "job")


def test_odb_user_symbols_text_after_nets_and_pins_without_features(tmp_path):
    from fempcb.layout import read_layout
    B = "steps/brd/"
    sym = "UNITS=MM\nS P 0\nOB -0.5 -0.3 I\nOS -0.5 0.3\nOS 0.5 0.3\nOS 0.5 -0.3\nOS -0.5 -0.3\nOE\nSE\n"
    feat = ("UNITS=MM\n$0 r200\n$1 pad_sot23_1\n$2 rect1000x500\nL 0 0 5 0 0 P 0\nL 0 4 1 4 0 P 0\n"
            "P 3 3 1 P 0 0\nP 8.5 9 2 P 0 0\nP 9.5 9 2 P 0 0\n")
    eda = ("UNITS=MM\nLYR top bottom\nNET GND\nSNT TRC\nFID C 0 0\nSNT TOP T 0 0\nNET VCC\nSNT TOP T 0 1\n"
           "PKG R0603 1.0 -1 -0.5 1 0.5;\nPIN 1 S -0.5 0 0 U U\nFGR TEXT\nFID C 0 1\n")
    comp = "UNITS=MM\nCMP 0 9 9 0.0 N R1 RES ;0=1\nTOP 0 8.5 9 0 N 0 0 1\nTOP 1 9.5 9 0 N 1 0 2\n"
    lay = read_layout(_odb_job(tmp_path, {B + "layers/top/features": feat, B + "layers/bottom/features": "UNITS=MM\n",
                                          B + "eda/data": eda, B + "layers/comp_+_top/components": comp,
                                          "symbols/pad_sot23_1/features": sym}, steps=("panel", "brd")))
    assert {t.net for t in lay.tracks} == {"GND", ""}                # the text stroke keeps no net
    assert {p.name: p.net for p in lay.pads if p.ref} == {"R1.1": "GND", "R1.2": "VCC"}   # found by their place
    user = next(p for p in lay.pads if not p.ref)
    assert (round(user.w * 1e3, 3), round(user.h * 1e3, 3)) == (1.0, 0.6)                 # size of the drawn symbol


# ---- inputs nobody means: one clear line, never a pass on nothing
def test_project_with_a_misspelt_key_or_an_impossible_value_is_refused():
    from fempcb.validate import validate_project
    with open(os.path.join(HERE, "..", "examples", "demo", "demo.fempcb.json")) as fh:
        good = json.load(fh)
    validate_project(good)
    for change, text in ((lambda p: p.update(railz=p.pop("rails")), "did you mean 'rails'"),
                         (lambda p: p["limits"].update(drop_precent=3), "did you mean 'drop_percent'"),
                         (lambda p: p["thermal"]["components"][0].update(power_w=-5), "thermal.components[0].power_w"),
                         (lambda p: p["rails"][0]["sinks"][1].update(current=-2), "rails[0].sinks[1].current"),
                         (lambda p: p["limits"].update(drop_percent=0), "above zero"),
                         (lambda p: p["thermal"].update(h_top=0, h_bot=0, emissivity=0), "no way to lose heat"),
                         (lambda p: p["rails"][0]["sources"][0].pop("voltage"), "\"voltage\" is missing"),
                         (lambda p: p.update(rails={}), "rails must be a list")):
        bad = json.loads(json.dumps(good))
        change(bad)
        with pytest.raises(ValueError, match=re.escape(text)):
            validate_project(bad)
    with pytest.raises(ValueError):
        validate_project([])


def test_command_line_never_ends_in_a_traceback(capsys, tmp_path):
    from fempcb.cli import main
    demo = os.path.join(HERE, "..", "examples", "demo", "demo_board.hyp")
    empty = tmp_path / "only_board.fempcb.json"
    empty.write_text(json.dumps({"board": demo}))
    (tmp_path / "list.json").write_text("[]")
    for argv in (["run", str(empty), "--no-report"],                      # asks for no check: not a pass
                 ["run", str(tmp_path / "list.json"), "--no-report"],
                 ["heat", demo, "--power", "U1=1", "--hconv", "0", "--emissivity", "0"],
                 ["dcdrop", demo, "--net", "+3V3", "--source", "U1.2=3.3", "--sink", "U2=1", "--pitch", "0.001"],
                 ["synth", demo, "--layer", "Nope.Cu", "--z0", "50"],
                 ["compare", str(empty), str(empty)],
                 ["board", str(tmp_path / "missing.json")]):
        assert main(argv) == 2, argv
        err = capsys.readouterr().err
        assert "fempcb: error: " in err and "Traceback" not in err, argv
    for argv in (["xtalk", demo, "--rise", "-5"], ["gui", "--port", "99999"]):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2


def test_gui_refuses_other_origins_and_survives_a_bad_run_request():
    from fempcb.gui import make_server
    srv = make_server()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        req = urllib.request.Request(base + "/api/open", data=b'{"path": "__demo__"}',
                                     headers={"Origin": "http://evil.example"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 403
        for _ in range(2):                                   # the second answer is the same: nothing is stuck
            out = json.loads(urllib.request.urlopen(urllib.request.Request(base + "/api/run", data=b"{}")).read())
            assert "board" in out["error"] and "progress" not in out["error"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_places_are_printed_the_way_the_kicad_editor_counts_them(tmp_path):
    from fempcb.project import run_project
    lay = read_layout(os.path.join(DATA, "mini_v7.kicad_pcb"))
    assert lay.y_down and not read_layout(os.path.join(DATA, "mini_ipc2581.xml")).y_down
    v = lay.vias[0]
    assert v.y < 0                                           # the analysis counts y upwards
    src, snk = [p for p in lay.pads if p.net == "VCC"][:2]
    res = run_project({"board": os.path.join(DATA, "mini_v7.kicad_pcb"),
                       "rails": [{"net": "VCC", "sources": [{"pads": src.name, "voltage": 5.0}],
                                  "sinks": [{"pads": snk.name, "current": 0.5}]}]})
    ats = [c["at"]["y_mm"] for c in res.to_dict()["checks"] if c.get("at")]
    assert ats and all(y > 0 for y in ats)                   # the file's own sign in the output


def test_radiation_of_a_hot_board_meets_the_energy_balance():
    """Radiation alone, and a hot board in still air: the lagged iteration used to diverge here."""
    from scipy.optimize import brentq
    sb, area = 5.670374419e-8, 2 * 0.06 * 0.04
    for h, power, e in ((0.0, 10.0, 0.9), (10.0, 24.0, 0.9), (0.0, 1.0, 0.3)):
        lay = Layout("hot")
        lay.stackup = [StackLayer("F.Cu", "copper", 35e-6), StackLayer("d", "dielectric", 1.5e-3, 4.3, 0.02),
                       StackLayer("B.Cu", "copper", 35e-6)]
        box = np.array([[0, 0], [60, 0], [60, 40], [0, 40]]) * 1e-3
        lay.outline = [box]
        lay.polygons = [Polygon("F.Cu", "GND", box), Polygon("B.Cu", "GND", box)]
        lay.components["U1"] = Component("U1", "", "", 0.03, 0.02, 0.0, "top", (0.0005, 0.0005, 0.0595, 0.0395))
        th = ThermalAnalysis(lay, h_top=h, h_bot=h, t_amb=25.0, emissivity=e)
        th.set_power("U1", power)
        r = th.solve()
        want = brentq(lambda t: h * area * (t - 298.15) + e * sb * area * (t**4 - 298.15**4) - power, 298, 2000) - 273.15
        mean = float(np.mean([np.nanmean(v) for v in r.temperature.values()]))
        assert abs(mean - want) < 0.01 * (want - 25.0) and not r.warnings


def _scan_board(tracks, planes, n_layers=4, d=0.1e-3, er=4.3):
    lay = Layout("z")
    names = ["F.Cu"] + [f"In{k}.Cu" for k in range(1, n_layers - 1)] + ["B.Cu"]
    for k, nm in enumerate(names):
        lay.stackup.append(StackLayer(nm, "copper", 35e-6))
        if k < n_layers - 1:
            lay.stackup.append(StackLayer(f"d{k}", "dielectric", d, er, 0.02))
    box = np.array([[0, 0], [80, 0], [80, 20], [0, 20]]) * 1e-3
    lay.outline = [box]
    for nm, shape, holes in planes:
        lay.polygons.append(Polygon(nm, "GND", box if shape is None else np.array(shape) * 1e-3,
                                    holes=[np.array(h) * 1e-3 for h in holes]))
    for nm, net, x0, x1, y, w in tracks:
        lay.tracks.append(Track(nm, net, x0 * 1e-3, y * 1e-3, x1 * 1e-3, y * 1e-3, w * 1e-3))
    return lay


def test_scan_fills_equal_dielectric_sheets_above_a_track():
    """Two sheets of the same thickness and material above the track are both there."""
    from fempcb.zscan import ImpedanceScan
    lay = _scan_board([("In2.Cu", "S", 10, 70, 10, 0.1)], [("F.Cu", None, []), ("B.Cu", None, [])])
    seg = [s for s in ImpedanceScan(lay, nets=["S"]).run().segments if s.net == "S"][0]
    assert seg.kind == "stripline" and abs(seg.eps_eff - 4.3) < 0.02      # was 3.9: the far sheet was air


def test_scan_pair_gap_is_measured_to_the_partner_copper():
    from fempcb.zscan import ImpedanceScan
    same = _scan_board([("F.Cu", "D_P", 10, 70, 10.0, 0.15), ("F.Cu", "D_N", 10, 70, 10.3, 0.15)],
                       [("In1.Cu", None, [])])
    short = _scan_board([("F.Cu", "D_P", 10, 70, 10.0, 0.15), ("F.Cu", "D_N", 10, 40, 10.3, 0.15),
                         ("F.Cu", "D_N", 40, 64, 10.3, 0.15)], [("In1.Cu", None, [])])
    za = ImpedanceScan(same, nets=["D_*"]).run().nets["D_P"].z_diff
    zb = ImpedanceScan(short, nets=["D_*"]).run().nets["D_P"].z_diff
    assert za and zb and abs(za - zb) < 0.01 * za            # a shorter or split partner is the same pair


def test_scan_cuts_a_track_where_its_reference_changes():
    from fempcb.zscan import ImpedanceScan
    void = [[35, 5], [45, 5], [45, 15], [35, 15]]
    lay = _scan_board([("F.Cu", "S", 20, 60, 10, 0.2)], [("B.Cu", None, [void])], n_layers=2, d=0.2e-3)
    r = ImpedanceScan(lay, nets=["S"]).run()
    none = sum(s.length for s in r.segments if s.kind == "none")
    assert abs(none - 10e-3) < 1.5e-3                        # the void (to the raster), not the whole 40 mm
    assert abs(sum(s.length for s in r.segments) - 40e-3) < 1e-6
    ends = _scan_board([("F.Cu", "S", 20, 55, 10, 0.2)], [("B.Cu", [[0, 0], [40, 0], [40, 20], [0, 20]], [])],
                       n_layers=2, d=0.2e-3)
    r = ImpedanceScan(ends, nets=["S"]).run()
    assert abs(sum(s.length for s in r.segments if s.kind == "none") - 15e-3) < 1.5e-3


def test_hyp_constructs_of_other_exporters(tmp_path):
    """Hand-made in the format as other tools write it (found by review, no real sample at hand)."""
    text = """{VERSION=2.14}
{UNITS=ENGLISH LENGTH}
{BOARD (PERIMETER_SEGMENT X1=0 Y1=0 X2=1 Y2=0) (PERIMETER_ARC X1=1 Y1=0 X2=1 Y2=1 XC=1 YC=0.5 R=0.5)
 (PERIMETER_SEGMENT X1=1 Y1=1 X2=0 Y2=1) (PERIMETER_SEGMENT X1=0 Y1=1 X2=0 Y2=0) () }
{STACKUP (SIGNAL T=0.0014 L="TOP") (DIELECTRIC T=0.06 C=4.5) (PLANE T=0.0014 L="GNDPLANE")
 (DIELECTRIC T=0.06 C=4.5) (SIGNAL T=0.0014 L="BOT")}
{PADSTACK=P1, 0 (TOP, 2, 0.06, 0.02, 90)}
{NET=SIG (SEG X1=0.1 Y1=0.1 X2=0.5 Y2=0.1 W=0.01 L="top") (PIN X=0.1 Y=0.1 R="U1.1" P=P1)
 (PIN X=0.5 Y=0.1 R="U1.9" P=NOPE) (VIA X=0.3 Y=0.1 D=0.012 L1="TOP" L2="BOT" S1X=0.03 S1Y=0.03)
 {POLYVOID ID=7 X=0.3 Y=0.5 (LINE X=0.4 Y=0.5) (LINE X=0.4 Y=0.6) (LINE X=0.3 Y=0.6) (LINE X=0.3 Y=0.5)}
 {POLYGON L="BOT" T=POUR W=0.0 ID=7 X=0.2 Y=0.4 (LINE X=0.6 Y=0.4) (LINE X=0.6 Y=0.7) (LINE X=0.2 Y=0.7) (LINE X=0.2 Y=0.4)}
 {POLYLINE L="TOP" W=0.01 X=0.6 Y=0.2 (LINE X=0.8 Y=0.2) (LINE X=0.8 Y=0.3) (LINE X=0.6 Y=0.3) (LINE X=0.6 Y=0.2)}
}
{END}
"""
    p = tmp_path / "other.hyp"
    p.write_text(text)
    lay = read_layout(str(p))
    x, y = lay.outline[0][:, 0], lay.outline[0][:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 25.4e-3**2
    assert abs(area - (1 + np.pi / 8)) < 0.01                 # the perimeter arc runs counter-clockwise
    assert len(lay.tracks) == 5 and {t.layer for t in lay.tracks} == {"TOP"}     # "top" is TOP; closed polyline
    assert [(q.shape, q.name) for q in lay.pads] == [("oval", "U1.1")]
    assert abs(lay.vias[0].size - 0.03 * 25.4e-3) < 1e-9
    assert len(lay.polygons[0].holes) == 1                    # the void came before its polygon
    assert any("pad stack" in w for w in lay.warnings) and any("GNDPLANE" in w for w in lay.warnings)


def _poured(length, width, n_cu=2, top_only=False, parts=()):
    """A bare board, poured on every copper layer (or on the top one only)."""
    from fempcb.layout import Component, Layout, Polygon, StackLayer
    lay = Layout("b")
    names = [f"L{k + 1}" for k in range(n_cu)]
    gaps = [1.5e-3] if n_cu == 2 else [0.2e-3, 1.0e-3, 0.2e-3]
    for k, nm in enumerate(names):
        lay.stackup.append(StackLayer(nm, "copper", 35e-6))
        if k < n_cu - 1:
            lay.stackup.append(StackLayer(f"d{k}", "dielectric", gaps[k]))
    box = np.array([[0, 0], [length, 0], [length, width], [0, width]], float)
    lay.outline = [box]
    for nm in names[:1] if top_only else names:
        lay.polygons.append(Polygon(nm, "GND", box))
    for ref, bb in parts:
        lay.components[ref] = Component(ref, "", "", 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3]), 0.0, "top",
                                        tuple(bb))
    return lay


def test_mount_resistance_holds_whatever_layers_carry_copper():
    """A screw of R K/W as the only way out: the copper at it sits P x R above the
    chassis, also when only one of four layers is poured there."""
    from fempcb.boardthermal import ThermalAnalysis
    for n_cu in (2, 4):
        lay = _poured(40e-3, 40e-3, n_cu, top_only=True, parts=[("U1", (15e-3, 15e-3, 25e-3, 25e-3))])
        th = ThermalAnalysis(lay, pitch=1e-3, h_top=0.0, h_bot=0.0, emissivity=0.0)
        th.set_power("U1", 2.0)
        th.add_mount(20e-3, 20e-3, 50.0, 4.0, 3e-3)
        r = th.solve()
        t = r.temperature["L1"]
        i, j = np.meshgrid(np.arange(t.shape[0]), np.arange(t.shape[1]), indexing="ij")
        at = float(np.mean(t[(i - 20) ** 2 + (j - 20) ** 2 <= 9]))      # over the contact
        assert abs(at - 58.0) < 0.5, (n_cu, at)              # 50 + 2 W x 4 K/W
        assert abs(r.power_to_sinks - 2.0) < 1e-6


def test_overlapping_sinks_each_keep_their_own_temperature():
    """Two mounts on the same place at 30 C and 70 C, 5 K/W each, 2 W: the board
    settles at (30 + 70) / 2 + 2 x 2.5 = 55 C, not near the last one given."""
    from fempcb.boardthermal import ThermalAnalysis
    lay = _poured(20e-3, 20e-3, parts=[("U1", (5e-3, 5e-3, 15e-3, 15e-3))])
    th = ThermalAnalysis(lay, pitch=1e-3, h_top=0.0, h_bot=0.0, emissivity=0.0)
    th.set_power("U1", 2.0)
    th.add_mount(10e-3, 10e-3, 30.0, 5.0, 30e-3)
    th.add_mount(10e-3, 10e-3, 70.0, 5.0, 30e-3)
    r = th.solve()
    mean = 0.5 * (np.nanmean(r.temperature["L1"]) + np.nanmean(r.temperature["L2"]))
    assert abs(mean - 55.0) < 0.5, mean
    assert abs(r.power_to_sinks - 2.0) < 1e-6


def test_edge_sink_length_is_the_board_edge():
    """A strip cooled at one short edge through r K m/W: the drop across the
    contact is P r / W, the two corner nodes counting half a pitch each."""
    from fempcb.boardthermal import ThermalAnalysis
    lay = _poured(100e-3, 10e-3, parts=[("U1", (90e-3, 2e-3, 98e-3, 8e-3))])
    th = ThermalAnalysis(lay, pitch=1e-3, h_top=0.0, h_bot=0.0, emissivity=0.0)
    th.set_power("U1", 0.5)
    th.add_edge_sink("left", 20.0, 0.3)
    r = th.solve()
    assert abs(r.t_min - 20.0 - 0.5 * 0.3 / 10e-3) < 0.3     # 15 K


def test_copper_temperature_is_not_counted_twice_when_coupled():
    """The same strip and current give the same end temperature whatever
    copper temperature the DC analysis was started from."""
    from fempcb.boardthermal import ThermalAnalysis, solve_board_electrothermal
    from fempcb.layout import Layout, Pad, Polygon, StackLayer
    from fempcb.pdn import DCAnalysis
    ends = []
    for start in (20.0, 80.0):
        lay = Layout("s")
        lay.stackup = [StackLayer("F.Cu", "copper", 35e-6), StackLayer("d", "dielectric", 1.5e-3),
                       StackLayer("B.Cu", "copper", 35e-6)]
        lay.outline = [np.array([[0, 0], [50e-3, 0], [50e-3, 20e-3], [0, 20e-3]], float)]
        lay.polygons.append(Polygon("F.Cu", "V", np.array([[5e-3, 8e-3], [45e-3, 8e-3], [45e-3, 12e-3],
                                                           [5e-3, 12e-3]], float)))
        lay.pads += [Pad("V", ("F.Cu",), 6e-3, 10e-3, "rect", 2e-3, 4e-3, 0.0, 0.0, "J1", "1"),
                     Pad("V", ("F.Cu",), 44e-3, 10e-3, "rect", 2e-3, 4e-3, 0.0, 0.0, "J2", "1")]
        dc = DCAnalysis(lay, "V", pitch=0.5e-3, temperature=start)
        dc.add_source("J1.1", 1.0)
        dc.add_sink("J2.1", 11.0)
        th = ThermalAnalysis(lay, pitch=1e-3, t_amb=25.0, h_top=10.0, h_bot=10.0, emissivity=0.0)
        _, rt, _ = solve_board_electrothermal([dc], th)
        ends.append(rt.t_max)
    assert abs(ends[0] - ends[1]) < 0.2, ends


def test_warm_up_time_is_measured_against_the_steady_value():
    """Time to 90 % refers to the steady rise: a run that is too short does
    not reach it, a long one gives about 2.3 time constants."""
    from fempcb.boardthermal import ThermalAnalysis
    lay = _poured(40e-3, 40e-3, parts=[("U1", (10e-3, 10e-3, 30e-3, 30e-3))])
    th = ThermalAnalysis(lay, pitch=2e-3, h_top=10.0, h_bot=10.0, emissivity=0.0)
    th.set_power("U1", 1.0)
    steady = th.solve().t_max
    tau = float(th._caps.sum()) / (20.0 * 40e-3 * 40e-3)
    short = th.solve_transient(tau, steps=200)
    assert short.time_to(0.9, final=steady) is None
    long = th.solve_transient(6 * tau, steps=600)
    assert abs(long.time_to(0.9, final=steady) / tau - 2.303) < 0.25


def test_zero_thetas_are_refused_or_honoured():
    from fempcb.boardthermal import ThermalAnalysis
    from fempcb.validate import validate_project
    with pytest.raises(ValueError):
        validate_project({"board": "x.kicad_pcb", "thermal": {"h_top": 10, "components": [
            {"ref": "U1", "power_w": 1, "theta_jb": 0}]}})
    lay = _poured(40e-3, 40e-3, parts=[("U1", (15e-3, 15e-3, 25e-3, 25e-3))])
    out = []
    for sa in (0.0, 1e-6, None):
        th = ThermalAnalysis(lay, pitch=2e-3, h_top=10.0, h_bot=10.0, emissivity=0.0)
        th.set_power("U1", 0.5, theta_jb=12.0, theta_jc=3.0, theta_sa=sa)
        out.append(th.solve().components[0].junction)
    assert abs(out[0] - out[1]) < 0.01 and out[2] > out[0] + 1.0      # a perfect sink is not "no sink"


def test_reports_say_which_way_a_limit_goes():
    from fempcb.project import Check, ProjectResult, _check
    from fempcb.report import junit_xml
    res = ProjectResult("b", "b.kicad_pcb", None, {})
    _check(res.checks, "tolerance", "yield", 97.3, 99.0, "%", lower=True)
    _check(res.checks, "thermal", "hottest point", 80.0, 105.0, "C")
    _check(res.checks, "rail V", "copper loss", 0.1, None, "W")
    assert res.checks[0].bound == "min" and res.checks[0].as_dict()["bound"] == "min"
    xml = junit_xml(res)
    assert "under the minimum 99 %" in xml and "exceeds" not in xml
    head = res.summary().splitlines()[0]
    assert "1 of 2 limits met" in head and "1 values without a limit" in head


def test_compare_follows_a_worst_load_that_moved():
    from fempcb.report import compare_results

    def run(sink, value, status="pass"):
        return {"name": "b", "checks": [
            {"group": "rail +3V3", "name": f"drop at {sink}", "value": value, "limit": 2.0, "unit": "%",
             "status": status},
            {"group": "thermal", "name": "hottest point of the board", "value": 60.0 + 100 * value, "limit": 105.0,
             "unit": "C", "status": "pass"}]}
    text, worse = compare_results(run("U3", 0.16), run("U2", 0.21))
    assert worse == 0 and "gone" not in text and "new" not in text
    assert "drop at U3 -> at U2: 0.16 -> 0.21 %" in text and "K)" in text
    text, worse = compare_results(run("U3", 0.16), run("U2", 2.5, "fail"))
    assert worse == 1 and "WORSE" in text and "new" not in text


def test_html_report_states_its_inputs(tmp_path):
    from fempcb.project import run_project
    from fempcb.report import html_report
    res = run_project(os.path.join(os.path.dirname(__file__), "..", "examples", "demo", "demo.fempcb.json"))
    page = html_report(res, figs={})
    assert "Inputs of this run" in page and "demo.fempcb.json" in page
    assert "board_temp_c" in page and "Ambient" in page and "limits met" in page
    n_pass = sum(c.status == "pass" for c in res.checks)
    assert f"<b>{n_pass}</b><span>limits met" in page


def test_part_off_the_board_is_named():
    from fempcb.boardthermal import ThermalAnalysis
    lay = _poured(40e-3, 40e-3, parts=[("U1", (15e-3, 15e-3, 25e-3, 25e-3)), ("U9", (60e-3, 10e-3, 70e-3, 20e-3))])
    th = ThermalAnalysis(lay, pitch=2e-3, h_top=10.0, h_bot=10.0, emissivity=0.0)
    th.set_power("U1", 0.5)
    th.set_power("U9", 0.5)
    r = th.solve()
    assert any("U9" in w and "off the board" in w for w in r.warnings)
    assert not any("U1" in w for w in r.warnings)
    assert abs(r.power_convected - 1.0) < 1e-6             # the heat is not lost


def test_board_properties_match_the_layer_sums():
    """Two full copper sheets on 1.5 mm of laminate: side by side in the
    plane, in series through the board."""
    from fempcb.boardthermal import board_properties
    pr = board_properties(_poured(40e-3, 30e-3), pitch=1e-3)
    t = 70e-6 + 1.5e-3
    assert abs(pr["area"] - 12e-4) < 1e-9 and abs(pr["thickness"] - t) < 1e-12
    assert [round(q["coverage"], 6) for q in pr["layers"]] == [1.0, 0.0, 1.0]
    assert abs(pr["k_inplane"] - (390 * 70e-6 + 0.3 * 1.5e-3) / t) < 1e-9
    assert abs(pr["k_through"] - t / (70e-6 / 390 + 1.5e-3 / 0.3)) < 1e-9
    half = board_properties(_poured(40e-3, 30e-3, top_only=True), pitch=1e-3)
    assert half["layers"][2]["coverage"] == 0.0 and half["k_inplane"] < 0.55 * pr["k_inplane"]
    from fempcb.cli import main
    assert main(["props", os.path.join(os.path.dirname(__file__), "..", "examples", "demo", "demo_board.hyp")]) in (0, None)


def test_report_gives_the_board_as_a_block():
    from fempcb.project import run_project
    from fempcb.report import html_report
    res = run_project(os.path.join(os.path.dirname(__file__), "..", "examples", "demo", "demo.fempcb.json"))
    blk = res.to_dict()["thermal"]["board_as_block"]
    assert 5 < blk["k_inplane"] < 80 and 0.3 <= blk["k_through"] < 5
    assert "The board as one block" in html_report(res, figs={})
    json.dumps(res.to_dict())


def test_compare_says_when_the_inputs_changed(tmp_path):
    from fempcb.project import load_project, run_project
    from fempcb.report import compare_results
    path = os.path.join(os.path.dirname(__file__), "..", "examples", "demo", "demo.fempcb.json")
    proj = load_project(path)
    for k in ("impedance", "channels", "crosstalk", "timing", "pdn", "return_vias", "clearance"):
        proj.pop(k, None)
    proj["thermal"].pop("transient_s", None)
    a = run_project(dict(proj)).to_dict()
    hot = json.loads(json.dumps({k: v for k, v in proj.items()}))
    hot["thermal"]["ambient_c"] = a["inputs"]["ambient_c"] + 15
    b = run_project(hot).to_dict()
    text, _ = compare_results(a, b)
    assert "not given the same inputs" in text and re.search(r"input    ambient_c: 40(\.0)? -> 55(\.0)?", text)
    same, _ = compare_results(a, a)
    assert "input" not in same


def test_warm_up_curve_is_second_order_in_time():
    """One time constant (an isothermal board): 63 % and 90 % of the rise at
    tau and 2.303 tau, within 1 % at 100 steps over ten time constants."""
    from fempcb.boardthermal import ThermalAnalysis
    lay = _poured(20e-3, 20e-3, parts=[("U1", (0.0, 0.0, 20e-3, 20e-3))])
    th = ThermalAnalysis(lay, pitch=2e-3, h_top=5.0, h_bot=5.0, emissivity=0.0)
    th.set_power("U1", 0.2)
    steady = th.solve().t_max
    tau = float(th._caps.sum()) / (10.0 * 20e-3 * 20e-3)
    tr = th.solve_transient(10 * tau, steps=100)
    assert abs(tr.time_to(0.632, final=steady) / tau - 1.0) < 0.01
    assert abs(tr.time_to(0.9, final=steady) / tau - 2.303) < 0.025
    assert abs(tr.t_max - steady) < 0.01


def test_kicad_plugin_compiles_for_kicads_python():
    """KiCad 7-10 ship Python 3.9: the launcher must parse there (it once did not parse at all)."""
    import ast
    base = os.path.join(os.path.dirname(__file__), "..", "kicad_plugin", "plugins")
    for name in ("__init__.py", "fempcb_action.py"):
        with open(os.path.join(base, name)) as fh:
            ast.parse(fh.read(), feature_version=(3, 9))


def test_altium_poured_copper_takes_the_net_of_its_polygon(demo, tmp_path):
    """Altium Designer stores poured copper without a net: the region points
    at its polygon, and the polygon has the net.  (Found on a real board, the
    HiFive1 rev B: every pour came out netless and the rails fell apart.)"""
    from fempcb.layout.altium_write import write_altium_binary
    path = str(tmp_path / "pours.PcbDoc")
    write_altium_binary(demo, path, as_pours=True)
    back = read_layout(path)
    want = sorted((p.net, len(p.points)) for p in demo.polygons)
    assert sorted((p.net, len(p.points)) for p in back.polygons) == want
    assert all(p.net for p in back.polygons)
    assert not any("no poured copper" in w for w in back.warnings)
