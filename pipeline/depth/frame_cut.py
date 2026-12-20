"""An observed cut is a sensor limit, not a physical crease.

When the incoming frame ends before the first one, continuing the old
rays outside that frame avoids folding the shape up into the last row.
The extension is only an allowance for first-view depth motion. The new
mesh, camera, evaluation mask and all measurements use the original grid.
"""

from copy import copy
from dataclasses import dataclass

import numpy as np

from base import ramp
from .contacts import grids
from .rays import smooth_image
from .turn import inverse


@dataclass
class Cut:
    allowed: np.ndarray
    zone: np.ndarray
    amount: np.ndarray
    prior: np.ndarray
    span: float

    def aperture(self, p):
        view = copy(p)
        view.bgrid = self.allowed
        return view

    def settle(self, q):
        diff = q[self.zone, 2] - self.prior
        q[self.zone, 2] += self.amount * (np.clip(diff, -0.16 * self.span, 0.16 * self.span) - diff)


def continue_first(p, seed, z):
    """Continue the neighbouring correction in range where observation ends."""
    f, c = p.f, p.c
    domain = p.bgrid
    last = np.nonzero(domain.any(axis=1))[0][-1]
    near = np.nonzero(p.grid.any(axis=1))[0][-1]
    width = p.span * c.scale
    look = p.y >= near - 6
    pos = c.project(f.unproject(p.q[look]))
    end = np.flatnonzero(domain[last])
    extend = max(0.0, np.max(pos[:, 1]) - last)
    grown = min(len(domain) - last - 1, int(np.ceil(extend + 0.025 * width)))
    if not grown or extend < 1.0:
        return None
    aperture = domain.copy()
    aperture[last + 1 : last + 1 + grown, end[0] : end[-1] + 1] = True
    cov = inverse(f, c, z, domain, p.sa)
    known = (cov > -9999) & p.grid
    moved = grids(p, seed) - grids(p, p.q)
    sigma = p.span * f.scale * 0.054
    allow = known & (abs(moved) < 0.18 * p.span)
    step = smooth_image(moved, allow, sigma)
    zone = p.y >= near - int(0.45 * width)
    prior = p.q[zone].copy()
    prior[:, 2] += step[p.y[zone], p.x[zone]]
    extra = c.project(f.unproject(prior))[:, 1] - last
    amount = ramp(-0.025 * width, 0.01 * width, extra)
    seed[zone, 2] += amount * (prior[:, 2] - seed[zone, 2])
    return Cut(aperture, zone, amount, prior[:, 2], p.span)
