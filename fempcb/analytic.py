"""Closed-form references used to validate the FEM solvers."""
from __future__ import annotations

import numpy as np
from scipy.special import ellipk

EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi
C0 = 1.0 / np.sqrt(EPS0 * MU0)
ETA0 = np.sqrt(MU0 / EPS0)


def microstrip_hammerstad(w, h, eps_r):
    """Hammerstad-Jensen (1980) zero-thickness microstrip: (Z0, eps_eff)."""
    u = w / h
    f = 6.0 + (2.0 * np.pi - 6.0) * np.exp(-((30.666 / u) ** 0.7528))
    z01 = ETA0 / (2.0 * np.pi) * np.log(f / u + np.sqrt(1.0 + (2.0 / u) ** 2))
    a = (1.0 + np.log((u**4 + (u / 52.0) ** 2) / (u**4 + 0.432)) / 49.0
         + np.log(1.0 + (u / 18.1) ** 3) / 18.7)
    b = 0.564 * ((eps_r - 0.9) / (eps_r + 3.0)) ** 0.053
    eps_eff = (eps_r + 1.0) / 2.0 + (eps_r - 1.0) / 2.0 * (1.0 + 10.0 / u) ** (-a * b)
    return z01 / np.sqrt(eps_eff), eps_eff


def _k_ratio(k):
    """K(k') / K(k) for modulus k."""
    return ellipk(1.0 - k * k) / ellipk(k * k)


def stripline_exact(w, b, eps_r):
    """Exact Z0 of a zero-thickness centred stripline (Cohn, conformal map)."""
    k = np.tanh(np.pi * w / (2.0 * b))
    return 30.0 * np.pi / np.sqrt(eps_r) * _k_ratio(k)


def coupled_stripline_exact(w, s, b, eps_r):
    """Exact (Z_even, Z_odd) of zero-thickness edge-coupled striplines (Cohn)."""
    t1 = np.tanh(np.pi * w / (2.0 * b))
    t2 = np.tanh(np.pi * (w + s) / (2.0 * b))
    ke = t1 * t2
    ko = t1 / t2
    scale = 30.0 * np.pi / np.sqrt(eps_r)
    return scale * _k_ratio(ke), scale * _k_ratio(ko)


def skin_resistance(f, sigma):
    """Surface resistance Rs = sqrt(pi f mu0 / sigma) in ohm/square."""
    return np.sqrt(np.pi * f * MU0 / sigma)


def ipc2221_rise(current, width, thickness, internal=False):
    """Temperature rise (K) of a trace from the IPC-2221 chart fit
    I = k dT^0.44 A^0.725 with A in square mils."""
    area = width * thickness / (25.4e-6) ** 2
    k = 0.024 if internal else 0.048
    return (current / (k * area**0.725)) ** (1.0 / 0.44)
