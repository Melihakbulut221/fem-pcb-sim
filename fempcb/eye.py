"""Eye diagram of a routed net from its S-parameters.

A matched driver sends a PRBS7 pattern with Gaussian edges; the response of
one bit is the inverse transform of the pulse spectrum times S21, and the
received wave is the sum of the shifted bit responses.  Folding it at the bit
period gives the eye.  Height and width are those of the inner opening, as a
share of the swing and of the bit period.

This is the channel alone: linear, both ends terminated in the reference
impedance, no package, no crosstalk, no jitter and no equalisation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def prbs7():
    state, bits = 0x7F, []
    for _ in range(127):
        new = ((state >> 6) ^ (state >> 5)) & 1
        bits.append(state & 1)
        state = ((state << 1) | new) & 0x7F
    return np.array(bits)


@dataclass
class EyeResult:
    bitrate: float
    rise_time: float
    height: float                  # inner opening / swing, at the best sampling instant (<= 0: closed)
    width: float                   # open part of the bit period at the middle level, in UI
    delay: float                   # of the main cursor, s
    t: np.ndarray = field(repr=False, default=None)        # one bit period, s, centred on the best instant
    traces: np.ndarray = field(repr=False, default=None)   # (bits, 2 * samples per UI) over two bit periods
    pulse: np.ndarray = field(repr=False, default=None)
    dt: float = 0.0

    def summary(self):
        ui = 1e12 / self.bitrate
        return (f"eye at {self.bitrate / 1e9:g} Gbit/s ({ui:.0f} ps per bit, {self.rise_time * 1e12:.0f} ps edges): "
                f"height {100 * self.height:.1f} % of the swing, width {self.width:.2f} UI")


def eye_diagram(s21, bitrate, rise_time=None, samples=32, min_window_ui=64, delay_hint=0.0):
    """Eye of a channel.

    ``s21`` is a function of a frequency array (Hz) that returns the complex
    transfer.  ``rise_time`` is the 10-90 % edge of the driver (default 0.25
    of the bit period).
    """
    T = 1.0 / float(bitrate)
    tr = 0.25 * T if rise_time is None else float(rise_time)
    m = int(samples)
    bits = prbs7()
    n_ui = int(max(min_window_ui, np.ceil(delay_hint / T) * 2 + 32))
    n_ui = int(2 ** np.ceil(np.log2(n_ui)))
    nt = n_ui * m
    dt = T / m
    f = np.fft.rfftfreq(nt, dt)
    fq = f.copy()
    fq[0] = f[1] * 1e-3                                     # the line model has no value at exactly zero
    h = np.asarray(s21(fq), complex)
    h[0] = abs(h[0])
    sigma = tr / 2.5631                                     # 10-90 % of a Gaussian step
    spec = T * np.sinc(f * T) * np.exp(-1j * np.pi * f * T) * np.exp(-2 * (np.pi * sigma * f) ** 2)
    pulse = np.fft.irfft(spec * h, nt) / dt                 # response to one bit of unit height
    L = len(bits) * m
    wave = np.zeros(L)
    idx = np.arange(nt)
    for n, b in enumerate(bits):
        if b:
            np.add.at(wave, (idx + n * m) % L, pulse)
    c = int(np.argmax(pulse))                               # main cursor
    offs = np.arange(-m, m + 1)
    mid = 0.5 * (wave.max() + wave.min())
    heights = np.empty(len(offs))
    open_ = np.empty(len(offs))                             # both rails on their own side of the middle
    for k, o in enumerate(offs):
        s = wave[(c + o + np.arange(len(bits)) * m) % L]
        one, zero = s[bits == 1].min(), s[bits == 0].max()
        heights[k] = one - zero
        open_[k] = min(one - mid, mid - zero)
    k0 = int(np.argmax(open_))
    width, k1, k2 = 0.0, k0, k0
    if open_[k0] > 0:
        while k1 > 0 and open_[k1 - 1] > 0:
            k1 -= 1
        while k2 < len(offs) - 1 and open_[k2 + 1] > 0:
            k2 += 1
        left = open_[k1] / (open_[k1] - open_[k1 - 1]) if k1 > 0 else 0.0          # linear crossings
        right = open_[k2] / (open_[k2] - open_[k2 + 1]) if k2 < len(offs) - 1 else 0.0
        width = min(1.0, (k2 - k1 + left + right) / m)
    top = np.flatnonzero(heights >= heights.max() - 1e-3 * abs(h[0]))
    kb = int(top[len(top) // 2])                            # tallest instant; the middle one on a flat top
    best = c + int(offs[kb])
    swing = float(abs(h[0])) or 1.0
    cols = (best - m + np.arange(2 * m))[None, :] + (np.arange(len(bits)) * m)[:, None]
    traces = wave[cols % L]
    return EyeResult(float(bitrate), tr, float(heights[kb] / swing), float(width), float(best * dt - 0.5 * T),
                     (np.arange(2 * m) - m) * dt, traces, pulse, dt)
