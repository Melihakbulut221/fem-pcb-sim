"""Transmission-line results: RLGC matrices, impedances, S-parameters."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .analytic import C0, MU0, skin_resistance


@dataclass
class TLine:
    """Per-unit-length model of an N-conductor line (plus ground).

    C and L are Maxwell matrices in F/m and H/m.  ``g_over_w`` is G/omega and
    ``r_geom`` the skin-effect geometry factor, so that
    ``G = omega * g_over_w`` and ``R_ac = Rs(f) * r_geom``.
    """

    names: list
    C: np.ndarray
    C0: np.ndarray
    L: np.ndarray
    g_over_w: np.ndarray
    r_geom: np.ndarray
    r_dc: np.ndarray
    sigma: float
    mesh: object = field(repr=False, default=None)
    potential: np.ndarray = field(repr=False, default=None)
    eps_tri: np.ndarray = field(repr=False, default=None)
    xsection: object = field(repr=False, default=None)

    @property
    def n(self):
        return len(self.names)

    # ------------------------------------------------------- lossless figures
    @property
    def z0(self):
        """Characteristic impedance sqrt(L_ii / C_ii) of each conductor (a
        scalar for a single line)."""
        z = np.sqrt(np.diag(self.L) / np.diag(self.C))
        return float(z[0]) if self.n == 1 else z

    @property
    def eps_eff(self):
        e = np.diag(self.C) / np.diag(self.C0)
        return float(e[0]) if self.n == 1 else e

    @property
    def velocity(self):
        return C0 / np.sqrt(self.eps_eff)

    @property
    def delay(self):
        """Propagation delay in s/m."""
        return 1.0 / self.velocity

    def pair(self, i=0, j=1):
        """Odd/even/differential/common figures for conductors i and j
        (assumed a symmetric pair; self terms are averaged)."""
        if self.n < 2:
            raise ValueError("need at least two signal conductors")
        ix = np.ix_([i, j], [i, j])
        # reduce to the pair with every other signal conductor grounded
        Cp = self.C[ix]
        Lp = np.linalg.inv(np.linalg.inv(self.L)[ix])
        C0p = self.C0[ix]
        ls, lm = 0.5 * (Lp[0, 0] + Lp[1, 1]), Lp[0, 1]
        cs, cm = 0.5 * (Cp[0, 0] + Cp[1, 1]), -Cp[0, 1]
        c0s, c0m = 0.5 * (C0p[0, 0] + C0p[1, 1]), -C0p[0, 1]
        z_odd = np.sqrt((ls - lm) / (cs + cm))
        z_even = np.sqrt((ls + lm) / (cs - cm))
        return {
            "z_odd": z_odd, "z_even": z_even,
            "z_diff": 2.0 * z_odd, "z_comm": 0.5 * z_even,
            "eps_odd": (cs + cm) / (c0s + c0m), "eps_even": (cs - cm) / (c0s - c0m),
            "k_next": 0.25 * (lm / ls + cm / cs),      # saturated backward coupling
            "k_fext": 0.5 * (cm / cs - lm / ls),       # forward coupling factor
        }

    # ------------------------------------------------------------------ lossy
    def rlgc(self, f, roughness_rq=0.0):
        """R, L, G, C matrices at frequency f (Hz).

        Conductor loss assumes well-developed skin effect; the diagonal is
        blended with the DC resistance so it stays sensible at low frequency.
        ``roughness_rq`` (m, RMS) applies the Hammerstad correction.
        """
        w = 2.0 * np.pi * f
        rs = skin_resistance(f, self.sigma)
        if roughness_rq > 0:
            delta = 1.0 / np.sqrt(np.pi * f * MU0 * self.sigma)
            rs = rs * (1.0 + 2.0 / np.pi * np.arctan(1.4 * (roughness_rq / delta) ** 2))
        r_ac = rs * self.r_geom
        R = r_ac.copy()
        d = np.diag_indices(self.n)
        R[d] = np.sqrt(np.diag(r_ac) ** 2 + self.r_dc**2)
        L = self.L + r_ac / w          # internal inductance of the skin layer
        G = w * self.g_over_w
        return R, L, G, self.C

    def gamma_z0(self, f, roughness_rq=0.0):
        """Complex propagation constant (1/m) and impedance of a single line."""
        if self.n != 1:
            raise ValueError("gamma_z0 is for single lines; use sparams()")
        R, L, G, C = (m[0, 0] for m in self.rlgc(f, roughness_rq))
        w = 2.0 * np.pi * f
        z, y = R + 1j * w * L, G + 1j * w * C
        return np.sqrt(z * y), np.sqrt(z / y)

    def attenuation_db(self, f, roughness_rq=0.0):
        """Attenuation in dB/m: (total, conductor part, dielectric part)."""
        if self.n != 1:
            raise ValueError("attenuation_db is for single lines")
        R, L, G, C = (m[0, 0] for m in self.rlgc(f, roughness_rq))
        z0 = np.sqrt(L / C)
        k = 20.0 / np.log(10.0)
        gamma, _ = self.gamma_z0(f, roughness_rq)
        return k * gamma.real, k * R / (2 * z0), k * G * z0 / 2

    def sparams(self, freqs, length, z_ref=50.0, roughness_rq=0.0):
        """Single-ended S-parameters of a line section of given length.

        Ports 1..N are the near ends of the conductors, N+1..2N the far ends.
        Returns an array of shape (len(freqs), 2N, 2N).
        """
        freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
        if np.any(freqs <= 0):
            raise ValueError("frequencies must be > 0")
        n = self.n
        out = np.empty((len(freqs), 2 * n, 2 * n), dtype=complex)
        eye = np.eye(2 * n)
        for k, f in enumerate(freqs):
            R, L, G, C = self.rlgc(f, roughness_rq)
            w = 2.0 * np.pi * f
            Z = R + 1j * w * L
            Y = G + 1j * w * C
            lam, T = np.linalg.eig(Z @ Y)
            g = np.sqrt(lam)
            g = np.where(g.real < 0, -g, g)
            Ti = np.linalg.inv(T)
            zc = (T * (1.0 / g)) @ Ti @ Z
            a = (T * (1.0 / np.tanh(g * length))) @ Ti @ zc
            b = (T * (1.0 / np.sinh(g * length))) @ Ti @ zc
            zp = np.block([[a, b], [b, a]])
            out[k] = (zp - z_ref * eye) @ np.linalg.inv(zp + z_ref * eye)
        return out

    def summary(self, f=None):
        lines = []
        if self.n == 1:
            lines.append(f"Z0       = {self.z0:8.3f} ohm")
            lines.append(f"eps_eff  = {self.eps_eff:8.4f}")
            lines.append(f"delay    = {self.delay * 1e9:8.4f} ns/m")
            lines.append(f"C        = {self.C[0, 0] * 1e12:8.3f} pF/m")
            lines.append(f"L        = {self.L[0, 0] * 1e9:8.3f} nH/m")
            if f:
                tot, ac, ad = self.attenuation_db(f)
                lines.append(f"loss @ {f / 1e9:g} GHz = {tot:.3f} dB/m "
                             f"(conductor {ac:.3f}, dielectric {ad:.3f})")
        else:
            for nm, z, e in zip(self.names, self.z0, self.eps_eff):
                lines.append(f"{nm}: Z0 = {z:.3f} ohm, eps_eff = {e:.4f}")
            if self.n == 2:
                p = self.pair()
                lines.append(f"Z_diff   = {p['z_diff']:8.3f} ohm   (Z_odd  {p['z_odd']:.3f})")
                lines.append(f"Z_comm   = {p['z_comm']:8.3f} ohm   (Z_even {p['z_even']:.3f})")
                lines.append(f"k_NEXT   = {p['k_next']:8.4f}")
                lines.append(f"k_FEXT   = {p['k_fext']:8.4f}")
            with np.printoptions(precision=3, suppress=True):
                lines.append("C [pF/m] =\n" + str(self.C * 1e12))
                lines.append("L [nH/m] =\n" + str(self.L * 1e9))
        return "\n".join(lines)


def write_touchstone(path, freqs, s, z_ref=50.0):
    """Write S-parameters (nf, n, n) to a Touchstone v1 file (Hz, RI)."""
    s = np.asarray(s)
    n = s.shape[1]
    with open(path, "w") as fh:
        fh.write("! fempcb 2-D FEM field solver\n")
        fh.write(f"# Hz S RI R {z_ref:g}\n")
        for f, m in zip(freqs, s):
            if n == 2:  # Touchstone 2-port order: S11 S21 S12 S22
                vals = [m[0, 0], m[1, 0], m[0, 1], m[1, 1]]
                fh.write(f"{f:.6e} " + " ".join(f"{v.real:.9e} {v.imag:.9e}" for v in vals) + "\n")
                continue
            first = True
            for row in m:
                for c0 in range(0, n, 4):
                    chunk = " ".join(f"{v.real:.9e} {v.imag:.9e}" for v in row[c0:c0 + 4])
                    fh.write((f"{f:.6e} " if first else "  ") + chunk + "\n")
                    first = False
