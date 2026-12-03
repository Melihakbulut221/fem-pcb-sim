import numpy as np
import pytest

from fempcb import fem
from fempcb.mesh import graded_axis, merge_breaks, tensor_mesh


def _unit_square(n):
    x = np.linspace(0.0, 1.0, n + 1)
    return tensor_mesh(x, x)[0]


def test_mesh_area_and_orientation():
    mesh = _unit_square(8)
    assert mesh.n_tris == 2 * 64
    assert mesh.area.sum() == pytest.approx(1.0)


def test_graded_axis_hits_breaks_and_grades():
    pairs = merge_breaks([(0.0, 0.1), (1.0, 0.1), (0.4, 0.001), (0.4 + 1e-15, 0.5)], 1e-12)
    x = graded_axis(pairs, 0.1, 1.3)
    assert x[0] == 0.0 and x[-1] == 1.0
    assert np.any(np.isclose(x, 0.4, atol=1e-14))
    d = np.diff(x)
    assert d.min() < 0.002 and d.max() < 0.11  # rescaled to fit, so only ~h_max
    assert np.all(d > 0)


def test_linear_field_is_exact():
    """P1 elements reproduce a linear potential to round-off."""
    mesh = _unit_square(6)
    K = fem.stiffness(mesh, 2.5)
    x, y = mesh.nodes.T
    exact = 3.0 * x - 2.0 * y + 1.0
    bnd = np.flatnonzero((x == 0) | (x == 1) | (y == 0) | (y == 1))
    u = fem.solve(K, np.zeros(mesh.n_nodes), bnd, exact[bnd])
    assert np.allclose(u, exact, atol=1e-12)
    g = mesh.gradient(u)
    assert np.allclose(g, [3.0, -2.0])


def test_poisson_converges_second_order():
    """-lap(u) = 2 pi^2 sin(pi x) sin(pi y), u = 0 on the boundary."""
    errs = []
    for n in (8, 16, 32):
        mesh = _unit_square(n)
        x, y = mesh.nodes.T
        cx, cy = mesh.centroid.T
        K = fem.stiffness(mesh, 1.0)
        f = fem.load(mesh, 2 * np.pi**2 * np.sin(np.pi * cx) * np.sin(np.pi * cy))
        bnd = np.flatnonzero((x == 0) | (x == 1) | (y == 0) | (y == 1))
        u = fem.solve(K, f, bnd, 0.0)
        errs.append(np.abs(u - np.sin(np.pi * x) * np.sin(np.pi * y)).max())
    rate = np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])
    assert min(rate) > 1.8


def test_mass_matrix_integrates_constants():
    mesh = _unit_square(5)
    M = fem.mass(mesh, 3.0)
    assert M.sum() == pytest.approx(3.0)
    assert fem.load(mesh, 4.0).sum() == pytest.approx(4.0)
