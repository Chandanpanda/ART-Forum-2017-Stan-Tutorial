"""A printed part as outlines pushed through a depth, less others.

Every part of firstbar.py is one of these, and each question asked of it is
asked of the same outlines: does a rod clear it (`distance`), what does it
weigh (`volume`), does it print without supports (`overhang`).  Lengths in mm.
"""
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np

LAYER_MM = 0.2
WALL_MM = 1.6                      # the thinnest wall asked for: four lines of a 0.4 mm nozzle
SKIN_MM = 1.0                      # five layers under and over what is only filled in loosely


def box(a0, a1, b0, b1):
    return np.array([(a0, b0), (a1, b0), (a1, b1), (a0, b1)], float)


def disc(a, b, d, n=48):
    t = 2 * np.pi * np.arange(n) / n
    return np.stack([a + d / 2 * np.cos(t), b + d / 2 * np.sin(t)], 1)


def octagon(a, b, wide):
    """`wide` across its flats, two of them level: round enough, and printed
    lying down it needs nothing under it."""
    t = np.pi / 4 * (np.arange(8) + 0.5)
    return np.array([a, b]) + wide / 2 / np.cos(np.pi / 8) * np.stack([np.cos(t), np.sin(t)], 1)


def slot(a, b, wide, top):
    """Open at `top`, with a round bottom centred on (a, b)."""
    t = np.pi * (1 + np.arange(25) / 24)
    return np.concatenate([np.array([a, b]) + wide / 2 * np.stack([np.cos(t), np.sin(t)], 1), [(a + wide / 2, top), (a - wide / 2, top)]])


def within(q, outline):
    """Which of the points q (n, 2) lie inside a closed outline (m, 2)."""
    a, b = outline, np.roll(outline, -1, 0)
    e, v = b - a, q[:, None] - a
    left = e[:, 0] * v[:, :, 1] - e[:, 1] * v[:, :, 0]
    above, passed = v[:, :, 1] >= 0, q[:, None, 1] >= b[:, 1]
    return ((above & ~passed & (left > 0)) | (~above & passed & (left < 0))).sum(1) % 2 == 1


@dataclass(frozen=True)
class Prism:
    """`outline`, (n, 2), drawn in the two axes that follow `axis` in the
    order x y z x, pushed along it from lo to hi."""
    axis:    int
    lo:      float
    hi:      float
    outline: np.ndarray

    @property
    def across(self):
        return [(self.axis + 1) % 3, (self.axis + 2) % 3]

    def distance(self, P):
        """mm from each point of P (n, 3) to the surface, negative inside."""
        w, q = P[:, self.axis], P[:, self.across]
        a = self.outline
        e, v = np.roll(a, -1, 0) - a, q[:, None] - a
        near = v - e * np.clip((v * e).sum(2) / (e * e).sum(1), 0, 1)[:, :, None]
        flat = np.sqrt((near ** 2).sum(2).min(1)) * np.where(within(q, a), -1, 1)
        deep = np.abs(w - (self.lo + self.hi) / 2) - (self.hi - self.lo) / 2
        return np.hypot(np.maximum(flat, 0), np.maximum(deep, 0)) + np.minimum(np.maximum(flat, deep), 0)

    def filled(self, ax):
        """Which points of the grid with these three axes lie inside."""
        a, b = (ax[k] for k in self.across)
        q = np.stack(np.meshgrid(a, b, indexing="ij"), -1).reshape(-1, 2)
        w = ax[self.axis]
        out = ((w > self.lo) & (w < self.hi))[:, None, None] & within(q, self.outline).reshape(len(a), len(b))
        return np.moveaxis(out, [0, 1, 2], [self.axis] + self.across)

    @property
    def extent(self):
        """(lowest, highest) corner."""
        out = np.empty((2, 3))
        out[:, self.axis] = self.lo, self.hi
        out[:, self.across] = self.outline.min(0), self.outline.max(0)
        return out


@dataclass(frozen=True)
class Part:
    """`solid` less `holes`.  It is printed standing on its lowest face along
    the axis `up`."""
    name:  str
    solid: tuple
    holes: tuple = ()
    up:    int = 0

    def distance(self, P):
        """mm from each point of P to the surface, negative inside.  Near the
        edge of a hole it may say less than there is, never more."""
        P = np.asarray(P, float).reshape(-1, 3)
        d = np.min([s.distance(P) for s in self.solid], 0)
        return np.max([d] + [-h.distance(P) for h in self.holes], 0)

    @property
    def extent(self):
        e = np.array([s.extent for s in self.solid])
        return np.array([e[:, 0].min(0), e[:, 1].max(0)])

    def filled(self, step):
        """(cells, axes x y z, True where there is plastic; mm^3 a cell)"""
        lo, hi = self.extent
        n = np.ceil((hi - lo) / step - 1e-9).astype(int)
        ax = [a + (np.arange(k) + 0.5) * (b - a) / k for a, b, k in zip(lo, hi, n)]
        got = np.any([s.filled(ax) for s in self.solid], 0)
        for h in self.holes:
            got &= ~h.filled(ax)
        return got, float(np.prod((hi - lo) / n))

    @cached_property
    def volume(self):
        """mm^3"""
        got, cell = self.filled(max(0.1, float(np.cbrt(np.prod(np.ptp(self.extent, 0)) / 1e6))))
        return got.sum() * cell

    def plastic(self, infill):
        """mm^3 the printer lays down: walls of WALL_MM round every layer, a
        skin under and over, and `infill`, 0 to 1, of what is left inside.
        Sampled finely enough to weigh a part of thin walls to a per cent."""
        step = float(np.cbrt(np.prod(np.ptp(self.extent, 0)) / 4e6))
        got, cell = self.filled(step)
        if infill == 1:
            return got.sum() * cell
        layers = np.pad(np.moveaxis(got, self.up, 0), 1)
        inside = np.array([cv2.distanceTransform(q.astype(np.uint8), cv2.DIST_L2, 5) * step > WALL_MM for q in layers])
        for k in range(1, int(np.ceil(SKIN_MM / step)) + 1):
            inside[k:] &= layers[:-k]
            inside[:-k] &= layers[k:]
        return (got.sum() - (1 - infill) * inside.sum()) * cell

    def overhang(self):
        """mm: the furthest any of it lies from what holds it up as it is
        printed layer by layer: half the width of its widest bridge."""
        cells = np.moveaxis(self.filled(LAYER_MM)[0], self.up, 0)
        worst = 0.0
        for below, layer in zip(cells, cells[1:]):
            held = layer & below
            if (layer & ~below).any():
                if not held.any():
                    return np.inf
                far = cv2.distanceTransform((~held).astype(np.uint8), cv2.DIST_L2, 5) * LAYER_MM
                worst = max(worst, float(far[layer].max()))
        return worst
