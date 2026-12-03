"""Ready-made cross-sections for the common PCB line types (SI units)."""
from __future__ import annotations

from .xsection import CrossSection


def microstrip(w, h, eps_r, t=0.0, tand=0.0, n=1, s=None, mask_t=0.0, mask_eps=3.5,
               mask_tand=0.02, margin=None, sigma=5.8e7):
    """Microstrip (n = 1) or edge-coupled microstrips (n >= 2, gap ``s``).

    ``mask_t`` > 0 adds a conformal-ish solder mask of that thickness over
    the laminate and the traces.
    """
    if n > 1 and s is None:
        raise ValueError("gap s is required for coupled lines")
    span = n * w + (n - 1) * (s or 0.0)
    margin = 12.0 * h + 2.0 * span if margin is None else margin
    width = span + 2.0 * margin
    height = h + t + min(margin, 12.0 * h + 2.0 * span)
    xs = CrossSection(width, height, sigma=sigma)
    xs.add_dielectric(0.0, h, eps_r, tand)
    x0 = margin + w / 2
    centers = [x0 + k * (w + (s or 0.0)) for k in range(n)]
    if mask_t > 0:
        xs.add_dielectric(h, h + mask_t, mask_eps, mask_tand)
        for c in centers:
            xs.add_dielectric(h, h + t + mask_t, mask_eps, mask_tand,
                              x0=c - w / 2 - mask_t, x1=c + w / 2 + mask_t)
    for k, c in enumerate(centers):
        xs.add_trace(_name(k, n), c, h, w, t)
    return xs


def stripline(w, b, eps_r, t=0.0, tand=0.0, n=1, s=None, h1=None, margin=None, sigma=5.8e7):
    """Stripline between two planes separated by ``b``; ``h1`` is the height
    of the trace bottom above the lower plane (default: centred)."""
    if n > 1 and s is None:
        raise ValueError("gap s is required for coupled lines")
    span = n * w + (n - 1) * (s or 0.0)
    margin = 4.0 * b + span if margin is None else margin
    width = span + 2.0 * margin
    xs = CrossSection(width, b, walls={"left": "pmc", "right": "pmc"}, sigma=sigma)
    xs.add_dielectric(0.0, b, eps_r, tand)
    y = (b - t) / 2 if h1 is None else h1
    x0 = margin + w / 2
    for k in range(n):
        xs.add_trace(_name(k, n), x0 + k * (w + (s or 0.0)), y, w, t)
    return xs


def _name(k, n):
    if n == 1:
        return "sig"
    if n == 2:
        return ("p", "n")[k]
    return f"s{k + 1}"
