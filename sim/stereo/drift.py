"""What can have moved since the bench calibration, as a prior.

The solver (bundle.py) sees some movements well and some not at all, and
for the second kind the answer is the prior's.  So the prior is about real
things in their own units: a mount that creeps, a sensor that shifts behind
its lens as it warms, a lens that breathes.  What the bench calibration got
wrong in the first place is added to it (rig.bench_sigma).
"""
from dataclasses import dataclass

import numpy as np

from . import bundle
from .rig import NAMES


@dataclass(frozen=True)
class Drift:
    """1 sigma of each movement between one calibration and the next, each
    lens on its own.  [VERIFY every line on the bench: `python3 -m
    stereo.field drift` logs what they add up to against temperature.]  The
    lens figures are sized on Elias, Eltner, Liebold & Maas 2020 (Sensors
    20(3) 643), who warmed a Pi camera v2.1 by some 35 K and saw points move
    by about 1.1 mrad, three of its pixels."""
    mount: float = 1.5e-3         # rad, each axis, right camera against left: glue, a knock, creep
    baseline: float = 0.3e-3      # m, across the baseline, each way
    centre_px: float = 3.0        # px of the full-resolution sensor, each way
    full_width: int = 3280        # px, the width that was said at
    focal: float = 5e-4           # relative
    k1: float = 1e-3
    k2: float = 1e-3
    k3: float = 1e-3
    decentre: float = 1e-4        # p1, p2: the lens tilting in its barrel

    def sigmas(self, rig):
        px = self.centre_px * rig.size[0] / self.full_width
        lens = (px, px, self.focal, self.k1, self.k2, self.k3, self.decentre, self.decentre)
        return np.array([self.mount] * 3 + [self.baseline] * 2 + list(lens) * 2)


def prior(rig, drift=Drift()):
    return bundle.Prior(np.zeros(len(NAMES)), np.diag(drift.sigmas(rig) ** 2 + rig.bench_sigma ** 2))


def drifted(rig, drift, rng, scale=1.0):
    """The rig as it stands after one random draw of every movement."""
    return rig.moved(rng.normal(0.0, scale * drift.sigmas(rig)))
