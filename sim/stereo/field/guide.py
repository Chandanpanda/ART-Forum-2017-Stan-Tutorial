"""Showing the cameras the board: what is still missing, and a picture taken by
itself whenever one adds to it.

Calibrating from pictures taken blind fails quietly.  The board was half out
of the picture, or never leaned, or never reached the corners, where a lens
bends most, and nobody knows until the ranges are wrong.  So the picture is
watched while the board is held up, and three things are asked for in turn:

    both    from a couple of metres, seen by both cameras, leaning each of
            four ways: how one camera sits against the other
    L, R    close to each lens, so that it covers at least one of the parts
            the picture is divided into: a corner of the board in every part,
            and leaning each of the four ways again

A picture is kept when it brings something that was missing and the board is
being held, not still on its way there.  It need not rest on anything: bench.py
solves for the motion of the hands, and the steadier they are, the fewer
pictures it takes.

Which camera is the left one is seen from the first pair: nearer things lie
further to the left in the right camera's picture.  So is one that is mounted
the other way up.  When a lens has been shown everything and bench.py is still
not sure enough of it, it is asked for the round again.
"""
import time

import cv2
import numpy as np

from . import bench, pairs
from .board import BOARD

ACROSS, DOWN = 6, 4       # parts of the picture, square ones
LEAN = np.radians(22.5)   # half way to the 45 degrees that tell most (Zhang 2000, fig. 6)
LEANS = ("left", "right", "top", "bottom")       # the edge of the board that is nearer
READOUT_US = 5e4          # first line to last, for a camera that does not say: the full-size Camera Module 2 takes 1/21 s
HELD_PX = 2.0             # further than this in one read-out, going by the last look, and the board is on its way somewhere.  In hands that
                          # sway by 2 mm, half of this takes half as long again to get through and is no better for it, and twice is no quicker


class Guide:
    def __init__(self, folder, square, board=BOARD):
        """folder: where the pictures are kept, as `capture` keeps them, so that
        `bench` can be run on them again; square: m, one square of the print."""
        self.folder, self.board = folder, board
        self.measured(square)
        self.seen, self.size, self.meta = {"L": [], "R": []}, None, {}
        self.lens = {}                                         # side: what can be said of its lens by the pictures kept so far
        parts = {(i, j) for i in range(DOWN) for j in range(ACROSS)}
        self.round = {"both": set(LEANS), "L": parts | set(LEANS), "R": parts | set(LEANS)}
        self.todo = {k: set(v) for k, v in self.round.items()}
        self.last, self.readout_s = None, READOUT_US * 1e-6    # (when, asked for what, where the board was) at the last look
        self.word, self.why = "unseen", ""

    def measured(self, square):
        """The squares are of this size, m: what was said before was not so."""
        self.square, self.obj = square, bench.flat(self.board, square)
        self.obj -= self.obj.mean(0)

    @property
    def stage(self):
        """What is being asked for; None when there is nothing left to."""
        return next((k for k in ("both", "L", "R") if self.todo[k]), None)

    @property
    def kept(self):
        return len(self.seen["L"])

    def look(self, L, R, meta=None, now=None):
        """One pair from the cameras.  Returns {side: corners, or None} for the
        cameras being asked, and leaves in `word` what came of it (see
        `judge`)."""
        self.size = L.shape[::-1]
        # from afar it is a small thing, and close to it may stick half a square out of the picture, which takes a larger one to see through
        sizes = (2 * bench.SMALL,) if self.stage == "both" else (bench.SMALL, 2 * bench.SMALL)
        c = {s: bench.find_board(im, self.board, sizes) for s, im in (("L", L), ("R", R)) if self.stage in ("both", s)}
        k, self.readout_s = self.kept, (meta or {}).get("readout_us", READOUT_US) * 1e-6
        self.judge(c, time.monotonic() if now is None else now)
        if self.kept > k:
            pairs.save(self.folder, k, L, R, meta)
            self.meta = meta or {}
        return c

    def judge(self, c, now):
        """The corners of one pair, c: {side: corners, or None}, seen `now` s.
        `word` is then: unseen; turned, one camera is not the same way up as the
        other; swapped, the right one is on the left; far, it has to be closer;
        had, it brings nothing new; moving; or got, and it is kept."""
        stage, last, self.last = self.stage, self.last, None
        if any(q is None for q in c.values()):
            self.word = "unseen"
            return
        if stage == "both" and turned(*(c[s][self.board[0] - 1] - c[s][0] for s in "LR")):
            self.word = "turned"
            return
        if stage == "both" and not self.kept and np.median(c["R"][:, 0] - c["L"][:, 0]) > 0:
            self.word = "swapped"
            return
        if stage != "both" and self.covers(c[stage]) < 1:
            self.word = "far"
            return
        self.last = now, stage, c
        nearer = leans(np.mean([self.lean(q, s) for s, q in c.items()], 0))              # both cameras: as from half way between them
        new = self.todo[stage] & (nearer if stage == "both" else nearer | self.parts(c[stage]))
        if not new:
            self.word = "had"
        elif last is None or last[1] != stage or max(creep(last[2][s], c[s], now - last[0], self.readout_s) for s in c) > HELD_PX:
            self.word = "moving"
        else:
            self.word = "got"
            for s in "LR":
                self.seen[s].append(c.get(s))
            self.lens = {}
            self.todo[stage] -= new
            if not self.todo[stage] and stage != "both":
                self.sure()

    def covers(self, c):
        """How many of the picture's parts the board is as large as."""
        W, H = self.size
        across, down = self.board
        outline = c[[0, across - 1, across * down - 1, across * (down - 1)]]
        return cv2.contourArea(outline.astype(np.float32)) / (W * H / (ACROSS * DOWN))

    def parts(self, c):
        """The parts of the picture that have one of its corners in them."""
        W, H = self.size
        return {(int(v * DOWN / H), int(u * ACROSS / W)) for u, v in c if 0 <= u < W and 0 <= v < H}

    def lean(self, c, side):
        """rad, (across, down): how far the board leans as the camera sees it,
        the way it faces against the way to it."""
        if side not in self.lens:
            seen = [q for q in self.seen[side] if q is not None]
            self.lens[side] = bench.simplest(seen, self.obj, self.size) if len(seen) > 2 else bench.nominal(self.size)
        r, t = bench.where(self.obj, c, self.lens[side])
        n = cv2.Rodrigues(r)[0][:, 2]
        n = n * np.sign(n @ t)                                 # out of its back
        return [np.arctan2(n[k], n[2]) - np.arctan2(t[k], t[2]) for k in (0, 1)]

    def sure(self):
        """Is each lens that has been shown everything known well enough?  One
        that is not goes round again.  The left one is judged by itself as soon
        as it is through, and at the end both are, just as `rig` will have
        them."""
        if self.stage:
            views = [(c, None) for c in self.seen["L"] if c is not None]
            q = bench.simplest([c for c, _ in views], self.obj, self.size)
            a, done = bench.Adjustment(views, self.obj, [q, q], (np.eye(3), np.zeros(3)), self.size[1]).solve(), "L"
        else:
            a, done = bench.adjusted(self.seen, self.size, self.board, self.square), "LR"
        self.why = ""
        for k, side in enumerate(done):
            px = a.unsure(k, self.size)
            if px > bench.ENOUGH_PX:
                self.todo[side] = set(self.round[side])
                self.why = "The %s lens is not known well enough yet: to %.2f px, and %.1f is needed.  Go round once more, %s." % (
                    ("left", "right")[k], px, bench.ENOUGH_PX, "closer and leaning more" if a.fit < 2 * bench.CORNER_PX else "in better light")

    def rig(self, baseline=None, name="stereo", say=lambda s: None):
        """The calibration, once there is nothing left to ask for."""
        return bench.as_told(bench.from_corners(self.seen, self.size, self.board, self.square, baseline, name, say), self.meta)


def turned(a, b):
    """Is the board's first row, as one camera sees it and as the other does,
    more than half a quarter turn apart?"""
    return a @ b < np.cos(np.pi / 4) * np.linalg.norm(a) * np.linalg.norm(b)


def leans(by):
    """Which of its edges are plainly nearer than the ones opposite."""
    x, y = by
    return {k for k, on in zip(LEANS, (x < -LEAN, x > LEAN, y < -LEAN, y > LEAN)) if on}


def creep(a, b, dt, readout_s):
    """px that the board moved while one picture was read out, going by how far
    it is from one look to the next: the furthest any corner of the plain
    stretch-and-turn that takes a to b goes."""
    A = np.column_stack([a, np.ones(len(a))])
    by = A @ np.linalg.lstsq(A, b - a, rcond=None)[0]
    return float(np.hypot(*by.T).max()) / max(dt, readout_s) * readout_s
