import numpy as np
import pytest

from fempcb import Board, PlaneDC, ThermalBoard, effective_k, mm, solve_electrothermal
from fempcb.cli import main


def _strip(length=40 * mm, width=5 * mm):
    return Board().add_rect(0, 0, length, width)


def test_strip_resistance_is_exact():
    length, width, t, sigma = 40 * mm, 5 * mm, 35e-6, 5.8e7
    dc = PlaneDC(_strip(length, width), t, sigma)
    dc.add_source("a", (0, 0, 0, width), 1.0)
    dc.add_source("b", (length, 0, length, width), 0.0)
    r = dc.solve(1 * mm)
    r_exact = length / (sigma * t * width)
    assert r.source_current["a"] == pytest.approx(1.0 / r_exact, rel=1e-9)
    assert r.source_current["b"] == pytest.approx(-1.0 / r_exact, rel=1e-9)
    assert r.power == pytest.approx(1.0 / r_exact, rel=1e-9)
    assert np.allclose(r.j_mag, 1.0 / r_exact / width)


def test_sink_current_is_conserved_and_drops_voltage():
    board = Board().add_rect(0, 0, 30 * mm, 20 * mm).cut_circle(15 * mm, 10 * mm, 2 * mm)
    dc = PlaneDC(board)
    dc.add_source("vrm", (0, 8 * mm, 2 * mm, 12 * mm), 1.0)
    dc.add_sink("cpu", (24 * mm, 6 * mm, 28 * mm, 14 * mm), 12.0)
    r = dc.solve(0.5 * mm)
    assert r.source_current["vrm"] == pytest.approx(12.0, rel=1e-9)
    assert r.voltage.max() == pytest.approx(1.0)
    assert r.sink_voltage["cpu"] < 1.0
    # power from the source = copper loss + power into the load
    assert r.power == pytest.approx(12.0 * (1.0 - r.sink_voltage["cpu"]), rel=1e-6)


def test_hole_raises_resistance():
    def resistance(board):
        dc = PlaneDC(board)
        dc.add_source("a", (0, 0, 0, 10 * mm), 1.0)
        dc.add_source("b", (20 * mm, 0, 20 * mm, 10 * mm), 0.0)
        return 1.0 / dc.solve(0.25 * mm).source_current["a"]

    solid = resistance(Board().add_rect(0, 0, 20 * mm, 10 * mm))
    holed = resistance(Board().add_rect(0, 0, 20 * mm, 10 * mm).cut_rect(9 * mm, 0, 11 * mm, 6 * mm))
    assert holed > 1.2 * solid


def test_dc_needs_a_source():
    with pytest.raises(ValueError):
        PlaneDC(_strip()).solve(1 * mm)


def test_uniform_heating_gives_uniform_rise():
    board = _strip()
    th = ThermalBoard(board, 20.0, 1.6 * mm, h_top=8.0, h_bot=4.0, t_amb=30.0)
    th.add_heat("all", (0, 0, 40 * mm, 5 * mm), 0.6)
    r = th.solve(1 * mm)
    rise = 0.6 / (40 * mm * 5 * mm) / 12.0
    assert np.allclose(r.temperature, 30.0 + rise)
    assert r.power_convected == pytest.approx(0.6)
    assert r.power_fixed == pytest.approx(0.0, abs=1e-9)


def test_fin_matches_analytic_profile():
    """Strip clamped to a hot wall at x = 0, insulated tip: classic fin."""
    length, width, k, t, h2 = 40 * mm, 5 * mm, 30.0, 1.0 * mm, 20.0
    th = ThermalBoard(_strip(length, width), k, t, h_top=h2 / 2, h_bot=h2 / 2, t_amb=25.0)
    th.add_fixed("wall", (0, 0, 0, width), 85.0)
    r = th.solve(0.25 * mm)
    m = np.sqrt(h2 / (k * t))
    x = r.mesh.nodes[:, 0]
    exact = 25.0 + 60.0 * np.cosh(m * (length - x)) / np.cosh(m * length)
    assert np.abs(r.temperature - exact).max() < 0.02
    q_exact = -np.sqrt(h2 * k * t) * width * 60.0 * np.tanh(m * length)
    assert r.power_fixed == pytest.approx(q_exact, rel=1e-3)


def test_effective_k():
    k, t = effective_k([(35e-6, 1.0), (1.5e-3, 0.0), (35e-6, 0.5)])
    assert t == pytest.approx(1.57e-3)
    assert k == pytest.approx((35e-6 * 390 + 1.5e-3 * 0.3 + 35e-6 * 195.15) / 1.57e-3)


def test_electrothermal_heats_copper_and_raises_loss():
    board = Board().add_rect(0, 0, 60 * mm, 4 * mm)
    dc = PlaneDC(board, 35e-6)
    dc.add_source("in", (0, 0, 0, 4 * mm), 0.0)
    dc.add_sink("load", (58 * mm, 0, 60 * mm, 4 * mm), 6.0)
    th = ThermalBoard(board, *effective_k([(35e-6, 1.0), (1.5e-3, 0.0)]), t_amb=20.0)
    cold = dc.solve(0.5 * mm)
    rd, rt, n_iter = solve_electrothermal(dc, th, 0.5 * mm)
    assert n_iter > 2
    assert rt.t_max > 30.0
    assert rd.power > cold.power * 1.03
    assert rt.power_convected == pytest.approx(rd.power, rel=1e-6)


def test_cli_runs(capsys, tmp_path):
    out = tmp_path / "ms.s2p"
    main(["microstrip", "--w", "0.36", "--h", "0.2", "--er", "4.3", "--tand", "0.02",
          "--f", "5e9", "--refine", "0.5", "--length", "25", "--out", str(out)])
    text = capsys.readouterr().out
    assert "Z0" in text and "dB/m" in text
    assert out.exists()
    main(["stripline", "--w", "0.12", "--b", "0.4", "--er", "3.6", "--s", "0.15", "--refine", "0.5"])
    assert "Z_diff" in capsys.readouterr().out
