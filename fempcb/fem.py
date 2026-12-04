"""P1 finite-element kernels for the scalar equation

    -div(k grad u) + c u = f

which covers every physics in this package: electrostatics (k = permittivity),
DC conduction in a copper sheet (k = sheet conductance) and steady heat
conduction with convection (k = k*t, c = film coefficient).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def _scatter(mesh, ke):
    """Assemble element matrices ke (n_tris, 3, 3) into a CSR matrix."""
    t = mesh.tris
    rows = np.repeat(t, 3, axis=1).ravel()
    cols = np.tile(t, (1, 3)).ravel()
    n = mesh.n_nodes
    return sp.coo_matrix((ke.ravel(), (rows, cols)), shape=(n, n)).tocsr()


def stiffness(mesh, k):
    """Stiffness matrix for coefficient ``k`` (scalar or per-triangle array)."""
    k = np.broadcast_to(np.asarray(k, dtype=float), (mesh.n_tris,))
    gx, gy = mesh.grad_coeffs()
    ke = (gx[:, :, None] * gx[:, None, :] + gy[:, :, None] * gy[:, None, :])
    ke = ke * (k * mesh.area)[:, None, None]
    return _scatter(mesh, ke)


def mass(mesh, c):
    """Consistent mass matrix for coefficient ``c`` (scalar or per-triangle)."""
    c = np.broadcast_to(np.asarray(c, dtype=float), (mesh.n_tris,))
    m0 = (np.ones((3, 3)) + np.eye(3)) / 12.0
    ke = m0[None, :, :] * (c * mesh.area)[:, None, None]
    return _scatter(mesh, ke)


def load(mesh, f):
    """Load vector for a per-triangle (piecewise constant) source density."""
    f = np.broadcast_to(np.asarray(f, dtype=float), (mesh.n_tris,))
    out = np.zeros(mesh.n_nodes)
    np.add.at(out, mesh.tris.ravel(), np.repeat(f * mesh.area / 3.0, 3))
    return out


def factor(A):
    """Sparse LU of a symmetric matrix (ordering chosen for symmetry, which is
    several times faster than the general default on these problems)."""
    return splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                options={"SymmetricMode": True})


def solve(A, rhs, fixed=None, values=None):
    """Solve A u = rhs with Dirichlet data ``u[fixed] = values``.

    ``rhs`` may be (n,) or (n, m) for several right-hand sides; ``values`` is
    then (n_fixed,) or (n_fixed, m).  The reduced matrix is factorised once.
    """
    n = A.shape[0]
    rhs = np.asarray(rhs, dtype=float)
    u = np.zeros_like(rhs)
    if fixed is None or len(fixed) == 0:
        free = np.arange(n)
    else:
        fixed = np.asarray(fixed)
        is_free = np.ones(n, dtype=bool)
        is_free[fixed] = False
        free = np.flatnonzero(is_free)
        u[fixed] = values
        rhs = rhs - A[:, fixed] @ u[fixed]
    if len(free):
        lu = factor(A[free][:, free])
        u[free] = lu.solve(rhs[free])
    return u
