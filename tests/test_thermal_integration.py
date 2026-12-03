import json
import pathlib

import numpy as np
import pytest

from fempcb import CrossSection, analytic, mm, presets, run_board
from fempcb.cli import main
from fempcb.thermal import ALPHA_CU

EXAMPLE = pathlib.Path(__file__).resolve().parent.parent / "examples" / "board_rail.json"


def _slab(w=2 * mm, h=0.5 * mm, t=0.05 * mm, k_d=0.4):
    """Copper sheet covering a dielectric slab: a 1-D heat path."""
    xs = CrossSection(w, h + t, walls={"left": "pmc", "right": "pmc", "top": "pmc"})
    xs.add_dielectric(0.0, h, 4.0, k_th=k_d)
    xs.add_trace("sig", w / 2, h, w, t)
    return xs


def test_slab_thermal_resistance_is_the_series_parallel_formula():
    w, h, t, k_d, h_top, h_bot = 2 * mm, 0.5 * mm, 0.05 * mm, 0.4, 12.0, 7.0
    th = _slab(w, h, t, k_d).thermal(h_top=h_top, h_bot=h_bot, t_amb=30.0)
    # copper is isothermal to 1e-6; up: film, down: slab then film
    g = w * (h_top + 1.0 / (h / k_d + 1.0 / h_bot))
    assert th.theta[0, 0] == pytest.approx(1.0 / g, rel=1e-5)
    assert th.r20[0] == pytest.approx(1.0 / (5.8e7 * w * t))


def test_copper_tempco_feedback_is_closed_form():
    th = _slab().thermal(t_amb=20.0)
    cur = 5.0
    res = th.solve(cur)
    p_cold = cur**2 * th.r20[0]
    rise = th.theta[0, 0] * p_cold / (1.0 - th.theta[0, 0] * p_cold * ALPHA_CU)
    assert res["rise"][0] == pytest.approx(rise)
    assert res["power"][0] == pytest.approx(p_cold * (1 + ALPHA_CU * rise))
    assert res["resistance"][0] > th.r20[0]
    assert np.allclose(th.field(cur).max(), res["temperature"][0], atol=0.01)
    with pytest.raises(RuntimeError, match="runaway"):
        th.solve(1e3)


def test_ampacity_round_trip_and_trends():
    make = lambda w, margin: presets.microstrip(w, 0.2 * mm, 4.3, t=0.035 * mm, margin=margin)
    narrow = make(0.5 * mm, 15 * mm).thermal()
    wide = make(2.0 * mm, 15 * mm).thermal()
    small_board = make(0.5 * mm, 4 * mm).thermal()
    amps = narrow.ampacity(20.0)
    assert narrow.solve(amps)["rise"][0] == pytest.approx(20.0)
    assert wide.ampacity(20.0) > amps > small_board.ampacity(20.0)
    # a trace over a plane runs cooler than the plane-less IPC-2221 chart
    assert analytic.ipc2221_rise(amps, 0.5 * mm, 0.035 * mm) > 20.0
    more_air = make(0.5 * mm, 15 * mm).thermal(h_top=40.0, h_bot=40.0)
    assert more_air.theta[0, 0] < narrow.theta[0, 0]


def test_plane_spreads_heat():
    xs = presets.microstrip(0.5 * mm, 0.2 * mm, 4.3, t=0.035 * mm, margin=15 * mm)
    assert xs.thermal(plane_t=0.0).theta[0, 0] > 2.0 * xs.thermal(plane_t=35e-6).theta[0, 0]


def test_neighbour_heating_in_a_pair():
    xs = presets.stripline(0.3 * mm, 0.4 * mm, 4.0, t=0.035 * mm, n=2, s=0.2 * mm, margin=20 * mm)
    th = xs.thermal()
    assert th.theta == pytest.approx(th.theta.T, rel=1e-6)
    assert 0 < th.theta[0, 1] < th.theta[0, 0]
    alone = th.solve([2.0, 0.0])
    both = th.solve([2.0, 2.0])
    assert both["rise"][0] > alone["rise"][0] > alone["rise"][1] > 0


def test_thermal_needs_thickness():
    with pytest.raises(ValueError, match="thickness"):
        presets.microstrip(0.3 * mm, 0.2 * mm, 4.3).thermal()


def test_board_file_coupled_and_single_physics(tmp_path):
    spec = json.loads(EXAMPLE.read_text())
    spec["mesh_mm"] = 1.0
    both = run_board(spec)
    assert both["iterations"] >= 2
    assert both["dc"].source_current["VRM"] == pytest.approx(25.0)
    assert both["thermal"].power_in == pytest.approx(both["dc"].power + 0.8, rel=1e-6)

    only_dc = run_board({k: spec[k] for k in ("mesh_mm", "outline", "copper")})
    assert set(only_dc) == {"dc"}
    assert only_dc["dc"].power < both["dc"].power      # cold copper loses less
    only_th = run_board({k: spec[k] for k in ("mesh_mm", "outline", "thermal")})
    assert set(only_th) == {"thermal"}
    assert only_th["thermal"].t_max < both["thermal"].t_max

    with pytest.raises(ValueError, match="nothing to solve"):
        run_board({"outline": spec["outline"]})
    with pytest.raises(ValueError, match="outline"):
        run_board({"copper": spec["copper"]})


def test_cli_board_and_trace_heating(capsys, tmp_path):
    spec = json.loads(EXAMPLE.read_text())
    spec["mesh_mm"] = 1.0
    path = tmp_path / "board.json"
    path.write_text(json.dumps(spec))
    png = tmp_path / "board.png"
    main(["board", str(path), "--plot", str(png)])
    text = capsys.readouterr().out
    assert "electro-thermal" in text and "T max" in text
    assert png.stat().st_size > 10_000

    main(["microstrip", "--w", "1.0", "--h", "0.2", "--er", "4.3", "--current", "3",
          "--refine", "0.5"])
    text = capsys.readouterr().out
    assert "Z0" in text and "rise" in text and "IPC-2221" in text
    with pytest.raises(SystemExit):
        main(["microstrip", "--w", "1.0", "--h", "0.2", "--er", "4.3", "--t", "0", "--current", "3"])
