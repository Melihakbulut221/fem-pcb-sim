import numpy as np
import pytest

from fempcb import CrossSection, analytic, mm, presets, write_touchstone
from fempcb.analytic import C0, EPS0, skin_resistance


def test_parallel_plate_c_l_and_skin_resistance():
    """Strip spanning a PMC-walled box: exact C, L and R are known."""
    w, h1, h2, er = 2 * mm, 0.2 * mm, 0.5 * mm, 3.0
    xs = CrossSection(w, h1 + h2, walls={"left": "pmc", "right": "pmc"})
    xs.add_dielectric(0.0, h1 + h2, er)
    xs.add_trace("sig", w / 2, h1, w)
    tl = xs.solve(refine=0.5)
    c = er * EPS0 * w * (1 / h1 + 1 / h2)
    assert tl.C[0, 0] == pytest.approx(c, rel=1e-9)
    assert tl.L[0, 0] * tl.C0[0, 0] == pytest.approx(1 / C0**2, rel=1e-9)
    assert tl.eps_eff == pytest.approx(er)
    # current splits between the two faces in proportion to 1/h
    i1 = (1 / h1) / (1 / h1 + 1 / h2)
    r_geom = 2.0 * (i1**2 + (1 - i1) ** 2) / w
    assert tl.r_geom[0, 0] == pytest.approx(r_geom, rel=1e-9)
    R = tl.rlgc(1e9)[0][0, 0]
    assert R == pytest.approx(skin_resistance(1e9, 5.8e7) * r_geom, rel=1e-9)


def test_layered_parallel_plate_and_loss_tangent():
    """Two dielectric layers in series, one of them lossy."""
    w, h = 1 * mm, 0.3 * mm
    xs = CrossSection(w, h, walls={"left": "pmc", "right": "pmc"})
    xs.add_dielectric(0.0, 0.1 * mm, 4.0, tand=0.02)
    xs.add_dielectric(0.1 * mm, 0.3 * mm, 2.0)
    xs.add_trace("sig", w / 2, h, w)  # lies on the top wall: needs pmc top
    xs.walls["top"] = "pmc"
    tl = xs.solve(refine=0.5)
    c1, c2 = 4.0 * EPS0 * w / (0.1 * mm), 2.0 * EPS0 * w / (0.2 * mm)
    assert tl.C[0, 0] == pytest.approx(c1 * c2 / (c1 + c2), rel=1e-9)
    # series capacitors: tan(delta)_eff = tand1 * C2 / (C1 + C2)
    tand_eff = tl.g_over_w[0, 0] / tl.C[0, 0]
    assert tand_eff == pytest.approx(0.02 * c2 / (c1 + c2), rel=1e-9)


@pytest.mark.parametrize("w_over_b", [0.2, 0.5, 1.0])
def test_stripline_matches_exact_conformal_map(w_over_b):
    b, er = 0.4 * mm, 4.0
    tl = presets.stripline(w_over_b * b, b, er).solve()
    assert tl.z0 == pytest.approx(analytic.stripline_exact(w_over_b * b, b, er), rel=4e-3)
    assert tl.eps_eff == pytest.approx(er, rel=1e-9)


def test_coupled_stripline_matches_exact_even_odd():
    w, s, b, er = 0.15 * mm, 0.15 * mm, 0.4 * mm, 4.0
    tl = presets.stripline(w, b, er, n=2, s=s).solve()
    p = tl.pair()
    ze, zo = analytic.coupled_stripline_exact(w, s, b, er)
    assert p["z_even"] == pytest.approx(ze, rel=4e-3)
    assert p["z_odd"] == pytest.approx(zo, rel=4e-3)
    assert p["z_diff"] == pytest.approx(2 * p["z_odd"])
    # homogeneous dielectric: no forward crosstalk, L C = mu eps
    assert abs(p["k_fext"]) < 1e-9
    assert np.allclose(tl.L @ tl.C, np.eye(2) * er / C0**2, rtol=1e-9, atol=1e-25)


@pytest.mark.parametrize("w_over_h", [0.5, 1.8, 4.0])
def test_microstrip_matches_hammerstad_jensen(w_over_h):
    h, er = 0.2 * mm, 4.3
    tl = presets.microstrip(w_over_h * h, h, er).solve(refine=0.7)
    z_ref, e_ref = analytic.microstrip_hammerstad(w_over_h * h, h, er)
    assert tl.z0 == pytest.approx(z_ref, rel=0.01)
    assert tl.eps_eff == pytest.approx(e_ref, rel=0.01)


def test_microstrip_pair_has_forward_crosstalk_and_ordering():
    tl = presets.microstrip(0.2 * mm, 0.12 * mm, 4.0, t=0.035 * mm, n=2, s=0.2 * mm).solve(refine=0.5)
    p = tl.pair()
    assert p["z_odd"] < tl.z0[0] < p["z_even"]
    assert p["eps_odd"] < p["eps_even"]          # odd mode has more field in air
    assert p["k_fext"] < 0 < p["k_next"]         # inductive coupling dominates
    assert tl.C[0, 1] < 0 and tl.L[0, 1] > 0     # Maxwell matrix signs
    assert tl.C[0, 0] == pytest.approx(tl.C[1, 1], rel=1e-6)


def test_thickness_lowers_impedance():
    thin = presets.microstrip(0.3 * mm, 0.2 * mm, 4.3).solve(refine=0.5)
    thick = presets.microstrip(0.3 * mm, 0.2 * mm, 4.3, t=0.07 * mm).solve(refine=0.5)
    assert thick.z0 < thin.z0


def test_sparams_of_matched_and_lossless_line():
    xs = presets.stripline(0.15 * mm, 0.4 * mm, 4.0)
    tl = xs.solve(refine=0.5)
    tl.r_geom[:] = 0.0  # make it lossless
    f, length = 3e9, 20 * mm
    s = tl.sparams([f], length, z_ref=tl.z0)[0]
    assert abs(s[0, 0]) < 1e-9
    assert s[1, 0] == pytest.approx(np.exp(-2j * np.pi * f * length * tl.delay), abs=1e-9)
    s50 = tl.sparams([f], length)[0]
    assert np.allclose(s50, s50.T)                                 # reciprocal
    assert np.allclose(s50.conj().T @ s50, np.eye(2), atol=1e-9)   # lossless


def test_sparams_lossy_pair_passive_and_touchstone(tmp_path):
    tl = presets.microstrip(0.2 * mm, 0.12 * mm, 4.0, t=0.035 * mm, tand=0.02,
                            n=2, s=0.2 * mm).solve(refine=0.5)
    freqs = np.array([1e8, 1e9, 1e10])
    s = tl.sparams(freqs, 50 * mm, roughness_rq=1e-6)
    assert s.shape == (3, 4, 4)
    for m in s:
        assert np.allclose(m, m.T, atol=1e-9)
        assert np.linalg.svd(m, compute_uv=False).max() < 1.0
    # loss grows with frequency; port 3 is the far end of line 1
    il = np.abs(s[:, 2, 0])
    assert il[0] > il[1] > il[2]
    path = tmp_path / "pair.s4p"
    write_touchstone(path, freqs, s)
    rows = [l for l in path.read_text().splitlines() if l[0] not in "!#"]
    assert len(rows) == 3 * 4
    first = np.array(rows[0].split(), dtype=float)
    assert first[0] == 1e8 and first[1] == pytest.approx(s[0, 0, 0].real)


def test_attenuation_split_matches_low_loss_formula():
    tl = presets.microstrip(0.36 * mm, 0.2 * mm, 4.3, t=0.035 * mm, tand=0.02).solve(refine=0.5)
    total, cond, diel = tl.attenuation_db(5e9)
    assert total == pytest.approx(cond + diel, rel=0.01)
    assert diel > cond > 0


def test_errors():
    xs = CrossSection(1 * mm, 1 * mm, walls={k: "pmc" for k in ("left", "right", "top", "bottom")})
    with pytest.raises(ValueError):
        xs.solve()
    xs.add_trace("a", 0.5 * mm, 0.5 * mm, 0.1 * mm)
    with pytest.raises(ValueError, match="ground"):
        xs.solve(refine=0.3)
    with pytest.raises(ValueError, match="duplicate"):
        xs.add_trace("a", 0.2 * mm, 0.5 * mm, 0.1 * mm)
