"""Ranges fast enough to look through, out of the same matcher.

field.tasks.measure straightens both pictures at full size and then matches.
Nearly all of that time goes into pixels nobody asks about.  Here:

    rough    both pictures shrunk to ACROSS pixels, straightened at that size
             and matched semi-globally: the shape of the whole view, to a
             pixel or two of the full picture
    exact    only the windows that are wanted, in the pictures AS TAKEN.  The
             window round a point is carried back out of the left lens, over
             the surface's lean and through the right lens by one 2 x 2
             matrix, and the right picture is read once.  A lens bends a
             window of fifteen pixels by a hundredth of one, so a matrix will do

check_live measures it against straightening first: the same scatter, no
bias, and several times quicker.

WHAT IS AT A POINT is asked with a finger.  `read` searches the whole row for
each of a grid of windows round it, believes the ones that look like one place
and like no other, and finds the surface they lie on.  The windows that agree
are averaged, with what neighbours share of the same noise counted (they
overlap), so a wall reads better than a wire.  The calibration's error is
every window's alike and does not average out.

A WINDOW IS WIDER THAN A POST, and the wall behind has more in it to match.  By
windows alone a finger on a post 15 to 25 px wide read the wall six times in
ten.  So the pixels that are like the one under the finger are asked as well,
by themselves.  Where they are plainly somewhere else, that is the answer; and
where they are plainly not on what the windows found and cannot say where they
are, there is none.

THE CAMERAS SAY WHEN THEY HAVE MOVED.  Up and down there is nothing but
misalignment: whatever the matches are out of line by, the cameras have moved
since they were calibrated.  A nod shows, and a roll; a turn sideways is a
range error and cannot be seen.  So the two that can, together, are taken as
the size of the one that cannot (`Look.shift_px`), and the errors stated grow
with it.  Of drift.py's own movements that covers 67 in 100 within one sigma
and 88 within two (check_live).

HOW FAR APART TWO THINGS ARE comes better than how far away either is
(`Quick.between`).  What the calibration has wrong moves both alike, so it
scales the gap between them and does not add to it: a gate 4 m wide seen from
100 m is known to a hundredth of itself and not to the metre its range is.
"""
import math
from dataclasses import dataclass, fields

import cv2
import numpy as np

from . import match, tracks
from .bundle import CALIBRATION_FLOOR_PX
from .match import MATCH_PX, SIGMA_IN_WINDOW, WINDOW

ACROSS = 410              # px, the rough picture: a quarter of the Camera Module 2's half size.
                          # Semi-global matching is right to a third of a pixel, and that
                          # times four is as far off as a window finds its way back from
STEP = 4                  # so from one size to the next the picture may grow this much, no more
LOSS = 2.385              # sigmas: Cauchy's
RATIO = 0.8               # Lowe's (2004): one thing is told from another when it differs less than this much of what the other does
NEAR_PX = 17.5            # px, and grey levels of 255: how far off and how unlike the pixel under the finger another may be and still
NEAR_GREY = 5 * 2.55      # count for one of its own.  Yoon & Kweon's (2006): 17.5 px, 5 of the hundred steps from black to white
STEEPEST = 1.0            # px a px: the steepest surface both eyes see the same way (Pollard, Mayhew & Frisby 1985)
OUT_PX = 3.0              # px: a match further than this from the row it ought to be on is another thing's
FAR = 3.0                 # sigmas of disparity: with fewer than this a range has no upper end to speak of


# ================================================================ THE MATCHING
def edges(L, pa):
    """Where, within the window round each whole raw pixel pa, the edges are
    that its sideways reading rests on: the middle of its gradient energy,
    (N, 2) px from pa."""
    h = WINDOW // 2
    gy, gx = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32)
    gx, gy = gx.ravel(), gy.ravel()
    x, y = pa[:, :1].astype(np.float32) + gx, pa[:, 1:].astype(np.float32) + gy
    a, b = (cv2.remap(L, x + k, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) for k in (1, -1))
    e = (a - b) ** 2 * np.exp(-(gx ** 2 + gy ** 2) / (2 * (SIGMA_IN_WINDOW * WINDOW) ** 2))
    e /= e.sum(1, keepdims=True) + 1e-6
    return np.stack([e @ gx, e @ gy], 1).astype(float)


def through(rig, L, R, u, v, d, dx=0.0, dy=0.0, rows=None):
    """The matches near straightened pixels (u, v), found in the pictures as
    taken, from disparity d and the surface's slope there.  Returns
    match.Matches in straightened pixels.

    rows: Look.rows, if it is known how far out of line the rows are and how
    well.  Left free each window moves up and down as it likes, and on streaky
    ground seen from low down, where a row further down is a different range,
    that is a different range.  A match far off its row is given no sigma.

    EACH IS PLACED WHERE ITS EDGES ARE, not at the middle of its window.  With
    one edge in a window its disparity is that edge's, whatever slope the
    window was given; said of the window's middle it is wrong by the slope's
    error times the distance.  On the ground close by that was 0.9 px and this
    way is 0.4 (check_live)."""
    if not np.size(u):                                  # a hand over the lens: there is not even noise to look for
        return match.Matches(*[np.zeros(0)] * len(fields(match.Matches)))
    f, k = rig.f, WINDOW // 2 + 5                       # the reading kernel reaches four past the window
    d, dx, dy = (np.broadcast_to(np.asarray(q, float), np.shape(u)) for q in (d, dx, dy))
    x, y = rig.norm(u, v)
    e = 0.0 if rows is None else (rows[0] + rows[1] * x) / f
    pa = np.floor(np.stack(rig.to_raw(x, y, x, y)[:2], 1))
    xl, yl = rig.from_raw(*(pa + 0.5).T, *(pa + 0.5).T)[:2]
    xr = xl - d / f
    h = (WINDOW // 2) / f
    mid, right, left, down, up = (np.stack(rig.to_raw(xl + a, yl + b, xr + a, yl + e + b), 1) for a, b in ((0, 0), (h, 0), (-h, 0), (0, h), (0, -h)))
    J = np.stack([right - left, down - up], -1) / (2 * h * f)      # raw pixels to a straightened one: rows uL, vL, uR, vR
    lean = np.zeros((len(pa), 2, 2))
    lean[:, 0, 0], lean[:, 0, 1], lean[:, 1, 1] = 1.0 - dx, -dy, 1.0
    M = J[:, 2:] @ lean @ np.linalg.inv(J[:, :2])
    p, ncc, sig, _ = match.align(L, R, pa, mid[:, 2:] - 0.5, M, vertical=True if rows is None else float(rows[2]))
    size = np.array([L.shape[1], L.shape[0]])
    whole = ((pa >= k) & (pa < size - k) & (p >= k) & (p < size - k)).all(1)
    c = edges(L, pa)
    ought = 0.0 if rows is None else rows[0] + rows[1] * xl
    xl, yl, xr, yr = rig.from_raw(*(pa + 0.5 + c).T, *(p + 0.5 + np.einsum("nij,nj->ni", M, c)).T)
    whole &= np.abs((yr - yl) * f - ought) < OUT_PX
    return match.Matches(*rig.pix(xl, yl), (xl - xr) * f, (yr - yl) * f, ncc, np.where(whole, sig[:, 0] / J[:, 2, 0], np.nan),
                         np.abs(p[:, 0] - mid[:, 2] + 0.5) / J[:, 2, 0])


def metres(rig, u, v, d, px):
    """(range, its 1 sigma), m, from the left lens along the line of sight."""
    x, y = rig.norm(u, v)
    r = rig.range(d) * np.sqrt(x ** 2 + y ** 2 + 1.0)
    return r, r / d * px


@dataclass
class Look:
    """One pair, looked at."""
    L:        np.ndarray            # the pictures as taken, for whoever asks more of them
    R:        np.ndarray
    small:    np.ndarray            # the left one straightened, ACROSS wide
    surface:  match.Surface         # in full-size pixels, on the small picture's grid
    m:        match.Matches         # wherever there was something to match, full-size pixels
    range_m:  np.ndarray
    sigma_m:  np.ndarray
    rows:     np.ndarray            # px, how far out of line the rows are: in the middle, more by for each unit of x across,
                                    # and 1 sigma of what that leaves
    shift_px: float                 # the two together: 1 sigma of what a turn sideways has done, which cannot be seen
    tone:     tuple                 # (gain, offset, noise): a grey of the right picture in the left one's, and 1 sigma of what is left


@dataclass
class Reading:
    u:       float                  # full-size straightened pixels: the finger's, or the nearest there is to see on what it is beside
    v:       float
    range_m: float                  # m, and 1 sigma of it: both infinite when all that can be said is that it is far
    sigma_m: float
    least_m: float                  # m, what it is beyond: two sigma nearer
    n:       int                    # how many windows agreed; 1 for a thing read by its own pixels
    d:       float                  # px, its disparity, and 1 sigma of that: what the matching has wrong, which is this
    match_px: float                 # reading's own, and what the calibration has, which is every reading's
    calibration_px: float


def good(m):
    """Which of `through`'s matches are to be believed."""
    return m.good(offset=np.inf)                            # it has looked at that itself


def alike(found):
    """[Matches] of the same windows found in several ways -> of each window
    the one that looks most alike, where any is good."""
    fit = np.stack([np.where(good(m), m.ncc, -1.0) for m in found])
    k, i = np.argmax(fit, 0), np.arange(fit.shape[1])
    return match.Matches(*[np.stack([getattr(m, f.name) for m in found])[k, i][fit.max(0) > 0] for f in fields(match.Matches)])


def out_of_line(rig, m):
    """(Look.rows, Look.shift_px).  A nod of one camera lifts everything; a
    turn about its own axis lifts one side and drops the other."""
    if len(m.u) < 3:
        return np.array([0.0, 0.0, 1.0]), 0.0
    A = np.stack([np.ones(len(m.u)), rig.norm(m.u, m.v)[0]], 1)
    w = np.ones(len(m.u))
    for _ in range(5):                                      # the matches that are wrong are not followed
        x = np.linalg.lstsq(A * w[:, None], m.e * w, rcond=None)[0]
        r = m.e - A @ x
        w = 1.0 / np.sqrt(1.0 + (r / (LOSS * max(1.4826 * float(np.median(np.abs(r))), 1e-3))) ** 2)
    return np.array([*x, max(1.4826 * float(np.median(np.abs(r))), 0.01)]), float(np.hypot(*x))


class Quick:
    """A rig with everything worked out that does not change from pair to pair."""

    def __init__(self, rig, d_max):
        self.rig, self.d_max = rig, float(d_max)
        self.k = max(1, int(round(rig.size[0] / ACROSS)))
        self.rough = rig.scaled(1.0 / self.k)
        self.maps = self.rough.maps()
        # px, what not knowing the calibration better leaves on the disparity of something far, over the picture.  Near by
        # it is a little different and does not matter
        W, H = rig.size
        self.unsure = rig.calibration_sigma_px(*np.meshgrid(np.linspace(0, W, 9), np.linspace(0, H, 7)), 0.0).astype(np.float32)
        # the sizes gone through between the rough picture and the full one
        s, self.steps = self.k, []
        while s > STEP:
            s = -(-s // STEP)
            self.steps.append((s, rig.scaled(1.0 / s)))

    def calibration_px(self, u, v, shift_px):
        """1 sigma of what every match round (u, v) has wrong alike: what
        recalibrating leaves, what the solver says it does not know, and what
        has been seen to move since."""
        W, H = self.rig.size
        x, y = (np.atleast_1d(np.asarray(q, np.float32)) for q in (np.asarray(u) / W * 8, np.asarray(v) / H * 6))
        c = cv2.remap(self.unsure, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel() if len(x) else x
        return np.sqrt(CALIBRATION_FLOOR_PX ** 2 + shift_px ** 2 + c ** 2)

    def look(self, L, R, n=300):
        """The whole view, exact at up to n points."""
        k = self.k
        l, r = tracks.rectify(self.rough, match.shrink(L, k), match.shrink(R, k), self.maps)
        s = match.coarse(l, r, self.d_max / k, scale=1)
        surface = match.Surface(s.d * k, s.dx, s.dy, k)
        apart = max(4, int(np.sqrt(l.size / n) / 1.5))            # px, so that n of them would fill the picture
        c = match.corners(l, n, apart, margin=match.WINDOW // k + 1) * k
        m = self.exact(L, R, c[:, 0], c[:, 1], *surface.at(c[:, 0], c[:, 1]))
        m = m.take(good(m) & (m.d > 0.5))
        rows, shift = out_of_line(self.rig, m)
        px = np.hypot(np.maximum(m.sigma, MATCH_PX), self.calibration_px(m.u, m.v, shift))
        return Look(L, R, l, surface, m, *metres(self.rig, m.u, m.v, m.d, px), rows, shift, self._tone(L, R, m))

    def exact(self, L, R, u, v, d, dx=0.0, dy=0.0):
        """`through`, by way of the sizes in between when the start is rough,
        beginning with the rough one itself: how far the rows are out of line
        is seen there, from much further off than a window would find its way
        at full size."""
        rows = None
        for s, rig in [(self.k, self.rough)] + self.steps:
            m = through(rig, match.shrink(L, s), match.shrink(R, s), u / s, v / s, d / s, dx, dy, rows and (rows[0] / s, rows[1] / s, np.inf))
            ok = good(m)
            if s < self.k:
                d = np.where(ok, m.d * s, np.nan)
            rows = tuple(out_of_line(rig, m.take(ok))[0] * s)
        return through(self.rig, L, R, u, v, d, dx, dy, (rows[0], rows[1], np.inf))

    def read(self, look, u, v, reach=3):
        """The Reading at straightened pixel (u, v), or None if there is
        nothing certain to say: by windows half overlapping, `reach` of them
        each way, and by the pixels under the finger."""
        half = WINDOW // 2
        g = np.arange(-reach, reach + 1) * half
        U, V = (q.ravel() for q in np.meshgrid(np.floor(u) + 0.5 + g, np.floor(v) + 0.5 + g))
        W, H = self.rig.size
        inside = (U > half) & (U < W - half) & (V > half) & (V < H - half)
        U, V = U[inside], V[inside]
        if not len(U):
            return None
        # what the windows round it are on, unless its own pixels are on something else
        thing, plane = self._under(look, u, v, self._around(look, U, V, u, v))
        if thing is not None:
            d, own, n = *thing, 1
        elif plane is not None:
            # said of the finger where it is in among what that surface was seen by: on ground seen from low down a pixel further
            # down is several metres nearer.  Where it is not, it may be on something blank beside it, and then of the nearest of that
            x, cov, m = plane
            h, n = np.array([1.0, 0.0, 0.0]), len(m.u)
            if cv2.pointPolygonTest(cv2.convexHull(np.stack([m.u, m.v], 1).astype(np.float32)), (u, v), False) < 0:
                i = np.argmin(np.hypot(m.u - u, m.v - v))
                h = np.array([1.0, m.u[i] - u, m.v[i] - v])
                u, v = float(m.u[i]), float(m.v[i])
            d, own = float(h @ x), float(np.sqrt(h @ cov @ h))
        else:
            return None
        cal = float(self.calibration_px(u, v, look.shift_px)[0])
        px = float(np.hypot(own, cal))
        least = float(metres(self.rig, u, v, max(d, 0.0) + 2 * px, 0.0)[0])
        z, sigma = (float(q) for q in metres(self.rig, u, v, d, px)) if d > FAR * px else (np.inf, np.inf)
        return Reading(float(u), float(v), z, sigma, least, n, d, own, cal)

    def between(self, a, b):
        """(m, 1 sigma) from one thing to another, or None if either is too
        far off to say.  a, b: (u, v, Reading), the pixels that were meant and
        what was read there."""
        if not np.isfinite([a[2].range_m, b[2].range_m]).all():
            return None
        P = [self.rig.range(r.d) * np.array([*self.rig.norm(u, v), 1.0]) for u, v, r in (a, b)]
        gap = float(np.linalg.norm(P[1] - P[0]))
        if gap == 0:
            return 0.0, 0.0
        along = (P[1] - P[0]) / gap
        ga, gb = along @ P[0] / a[2].d, -along @ P[1] / b[2].d      # m of gap to a pixel of either disparity
        cal = max(a[2].calibration_px, b[2].calibration_px)
        return gap, float(np.sqrt((ga * a[2].match_px) ** 2 + (gb * b[2].match_px) ** 2 + ((ga + gb) * cal) ** 2))

    def _around(self, look, U, V, u, v):
        """The surfaces that the windows round (U, V) are on, the one nearest
        (u, v) first, each when it is asked for: (plane, its covariance, the
        Matches on it)."""
        # a wall; and, where the rough map says it leans enough to show within a window, as it says
        lean = float(np.median(look.surface.at(U, V)[2]))
        found = []
        for lean in [0.0] + [lean] * (abs(lean) * (WINDOW // 2) > 0.5):
            d, sure = self._search(look, U, V, v, lean)
            found.append(through(self.rig, look.L, look.R, U, V, np.where(sure, d, np.nan), 0.0, lean, look.rows))
        # which surface they are on, and how it leans; then all of them again leaning like that.  One that looks nearly as much
        # alike as it ever did is on it.  The surface is then what those say, if they still make one.  Then without them, for the next
        m, best = alike(found), np.max([np.where(good(m), m.ncc, -1.0) for m in found], 0)
        while plane := self._surface(look, m, u, v):
            x, _, on = plane
            w = through(self.rig, look.L, look.R, U, V, np.stack([np.ones(len(U)), U - u, V - v], 1) @ x, *x[1:], look.rows)
            w = w.take(good(w) & ((1 - w.ncc) * RATIO ** 2 < 1 - best))
            plane = self._surface(look, w, u, v, x)
            if plane:
                yield plane[0], plane[1], w.take(plane[2])
            m = m.take(~on)

    def _tone(self, L, R, m):
        """Look.tone, from what is known to be the same in both pictures."""
        if len(m.u) < 10:
            return 1.0, 0.0, np.inf
        gy, gx = (q.ravel().astype(np.float32) for q in np.mgrid[-2:3, -2:3])
        a, b = (self._straight(im, side, (x[:, None] + gx).astype(np.float32), (y[:, None] + gy).astype(np.float32)).astype(float)
                for im, side, x, y in ((L, 0, m.u, m.v), (R, 1, m.u - m.d, m.v + m.e)))
        A, y = np.stack([b.mean(1), np.ones(len(b))], 1), a.mean(1)
        w = np.ones(len(y))
        for _ in range(5):
            x = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
            r = y - A @ x
            w = 1.0 / np.sqrt(1.0 + (r / (LOSS * max(1.4826 * float(np.median(np.abs(r))), 0.1))) ** 2)
        return float(x[0]), float(x[1]), max(1.4826 * float(np.median(np.abs(a - x[0] * b - x[1]))), 0.5)

    def _under(self, look, u, v, surfaces):
        """What is under the finger itself: ((disparity, 1 sigma), None) if it
        is a thing of its own, (None, one of `surfaces`), or (None, None).

        A window holds a post AND the wall behind it, and where the wall has
        more to match it is the wall that is found.  So the pixels round the
        finger are weighed by how near they are to it and how like it (Yoon &
        Kweon 2006), which leaves those of the thing it is on, and the row is
        searched for those.  They are believed against the windows when they
        fit there, and nowhere else on the row nearly as well."""
        h, top = int(NEAR_PX), int(self.d_max) + 1
        gy, gx = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32)
        x0, y0 = gx + np.float32(np.floor(u) + 0.5), gy + np.float32(np.floor(v) + 0.5)
        gain, offset, noise = look.tone
        up = np.float32(look.rows[:2] @ [1.0, self.rig.norm(u, v)[0]])
        right = lambda x, y: self._straight(look.R, 1, x, y + up).astype(np.float32) * np.float32(gain) + np.float32(offset)
        l = self._straight(look.L, 0, x0, y0).astype(np.float32)
        w = np.exp(-np.abs(l - l[h - 1:h + 2, h - 1:h + 2].mean()) / NEAR_GREY - np.hypot(gx, gy) / NEAR_PX)
        w /= w.sum()
        # 0 where a pixel is the same in both pictures but for noise, 1 where it is three sigma of that or more apart
        unlike = lambda e: np.minimum((e / (3 * noise)) ** 2, 1)
        # of the right picture, the least and the most within half a pixel of each of its own along the row (Birchfield & Tomasi 1998)
        r = right(*(q.astype(np.float32) for q in np.meshgrid(np.arange(-h - top - 1, h + 3) + x0[0, h], y0[:, 0])))
        side = (r[:, 1:] + r[:, :-1]) / 2
        a, b, r = side[:, :-1], side[:, 1:], r[:, 1:-1]
        lo, hi = np.minimum(np.minimum(a, b), r), np.maximum(np.maximum(a, b), r)
        differ = lambda l, lo, hi: unlike(np.maximum(np.maximum(l - hi, lo - l), 0))
        each = lambda q: np.lib.stride_tricks.sliding_window_view(q, 2 * h + 1, axis=1)[:, ::-1]      # by disparity, from -1
        c = np.einsum("isk,ik->s", differ(l[:, None], each(lo), each(hi)), w)
        k = int(np.argmin(c))
        best = max(float(c[k]), 1 / 9)                      # one sigma of noise is there however well it fits: on a blank patch all do
        rest = float(np.concatenate([c[:max(k - WINDOW // 2, 0)], c[k + WINDOW // 2 + 1:]]).min())
        found, on = [], []
        for s in surfaces:
            x = s[0]
            i, j = (gy + h).astype(int), np.round(gx + h + top - np.clip(x[0] + x[1] * gx + x[2] * gy, -1, top)).astype(int)
            found.append(s)
            on.append(float(np.sum(w * differ(l, lo[i, j], hi[i, j]))))
            if RATIO ** 2 * on[-1] < best:                  # nothing fits much better
                break
        if best < RATIO ** 2 * min([rest] + on) and not any(abs(k - 1 - s[0][0]) < 1.5 for s in found):
            # exactly where: read between the pixels, its outline with it.  And how well: leaving out a seventh of its rows at a
            # time, how much does that change (the jackknife)?
            step, parts = 0.25, 7
            D = np.arange(k - 4, k + 2 + step / 2, step)
            n, w = len(D), cv2.dilate(w, np.ones((3, 3)))
            r = right(np.concatenate([x0 - np.float32(d) for d in D]), np.tile(y0, (n, 1))).reshape(n, *l.shape)
            c = np.einsum("dij,ij->di", unlike(l - r), w)
            c = c.sum(1) - np.stack([0 * D] + [q.sum(1) for q in np.array_split(c, parts, 1)])
            i = np.clip(np.argmin(c, 1), 1, n - 2)
            a, b, e = (c[np.arange(parts + 1), i + q] for q in (-1, 0, 1))
            d = D[i] + step * np.clip((a - e) / 2 / np.maximum(a - 2 * b + e, 1e-9), -1, 1)
            return (float(d[0]), max(MATCH_PX, float(np.sqrt((parts - 1) * np.var(d[1:]))))), None
        if not found:
            return None, None
        i = int(np.argmin(on))
        i = i if on[i] < RATIO ** 2 * on[0] else 0
        return None, found[i] if on[i] < 0.5 else None      # more of its pixels say that it is than that it is not

    def _search(self, look, U, V, v, lean):
        """The whole row searched for the window round each of (U, V): (the
        disparity that looks most alike, whether to believe it).  It is
        believed when nothing else on the row looks nearly as much alike, a
        level edge looks the same all along its row; and when the window
        found, searched for in turn, leads back here and nowhere else.  What
        only one camera sees finds something too, but that has a partner of
        its own."""
        half, top = WINDOW // 2, int(self.d_max) + 2
        u0, u1 = int(U.min()) - half, int(U.max()) + half + 1
        v0, v1 = int(V.min()) - half, int(V.max()) + half + 1
        y, x = np.mgrid[v0:v1, u0 - top - 2:u1 + top + 2].astype(np.float32) + 0.5
        l = self._straight(look.L, 0, x, y)
        off = look.rows[:2] @ [1.0, self.rig.norm(float(U.mean()), v)[0]]
        r = self._straight(look.R, 1, x - np.float32(lean) * (y - np.float32(v)), y + np.float32(off))    # leaning, about the finger's row
        d, sure = np.zeros(len(U)), np.zeros(len(U), bool)
        def find(a, i, b, j, n):
            """The window of a at column i, along n columns of b from j: (which, whether it is the only one)."""
            q = cv2.matchTemplate(b[row, j:j + n + WINDOW - 1], a[row, i:i + WINDOW], cv2.TM_CCOEFF_NORMED)[0]
            k = int(np.argmax(q))
            rest = np.concatenate([q[:max(k - half, 0)], q[k + half + 1:]])
            return j + k, not len(rest) or 1 - q[k] < RATIO ** 2 * (1 - rest.max())
        for i, (a, b) in enumerate(zip(U.astype(int) - half - u0 + top + 2, V.astype(int) - half - v0)):
            row = slice(b, b + WINDOW)
            t = l[row, a:a + WINDOW]
            if t.max() - t.min() < 4:                       # nothing there but the sensor's own noise
                continue
            k, ok = find(l, a, r, a - top, top + 3)
            if ok:
                back, ok = find(r, k, l, k - 2, top + 3)
                sure[i] = ok and abs(back - a) < 2
            d[i] = a - k + lean * (V[i] - v)
        return d, sure

    def _straight(self, im, side, x, y):
        """A piece of one picture (or of it shrunk) straightened, for looking
        at and searching and not for measuring: the rough picture's maps, read
        in between."""
        k = self.k
        s = k * im.shape[1] / self.rig.size[0]
        q = [cv2.remap(m, x / k - 0.5, y / k - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for m in self.maps[side]]
        return cv2.remap(im, (q[0] + 0.5) * s - 0.5, (q[1] + 0.5) * s - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def cut(self, look, u, v, w, across):
        """The part of the left picture w pixels wide round (u, v), straight,
        `across` pixels wide, and (u, v, w, h) of what it is of: never beyond
        the picture's edge, and in the picture's own shape."""
        W, H = self.rig.size
        w = float(np.clip(w, 8, W))
        h = w * H / W
        u, v = float(np.clip(u, w / 2, W - w / 2)), float(np.clip(v, h / 2, H - h / 2))
        n = across, int(round(across * H / W))
        x, y = np.meshgrid(u + ((np.arange(n[0]) + 0.5) / n[0] - 0.5) * w, v + ((np.arange(n[1]) + 0.5) / n[1] - 0.5) * h)
        im = match.shrink(look.L, max(1, int(w / across)))      # shown smaller, or fine detail turns to speckle
        return self._straight(im, 0, x.astype(np.float32), y.astype(np.float32)), (u, v, w, h)

    def _surface(self, look, m, u, v, x=None, tries=200):
        """The plane d = x @ (1, u' - u, v' - v) nearest (u, v) that matches
        lie on: (x, its covariance, which are on it), or None.  With an x to
        start from it is that one, as they have it.

        A PLANE GOES THROUGH ANY THREE POINTS, so lying on one proves nothing.
        The matches on it have to be more than would fall there if every one
        were wrong and anywhere on its row (Desolneux, Moisan & Morel 2000:
        the number of such planes to be expected by chance is under one)."""
        n = len(m.u)
        if n < 2:
            return None
        at = np.stack([np.ones(n), m.u - u, m.v - v], 1)
        s = np.maximum(m.sigma, MATCH_PX)
        falls = np.log(np.minimum(6 * s / self.d_max, 1.0))           # the chance of each being on one by accident
        lf = np.array([math.lgamma(k + 1) for k in range(n + 1)])     # log k!
        def real(on, dof, tests):
            k = on.sum(-1)
            return (k > dof) & (np.log(tests) + lf[n - dof] - lf[np.maximum(k - dof, 0)] - lf[n - k] + on @ falls - dof * falls.min() < 0)
        if x is None:
            # planes to try (RANSAC): flat through each match, leaning as the rough map does there, and through any three
            _, dx, dy = look.surface.at(m.u, m.v)
            X = np.concatenate([np.stack([m.d, 0 * m.d, 0 * m.d], 1), np.stack([m.d - dx * at[:, 1] - dy * at[:, 2], dx, dy], 1)])
            dof = np.ones(len(X), int)
            if n > 3:
                t = np.random.default_rng(0).integers(0, n, (tries, 3))
                t = t[np.abs(np.linalg.det(at[t])) > WINDOW ** 2 / 4]      # not three in a row
                x3 = np.linalg.solve(at[t], m.d[t][..., None])[..., 0]
                x3 = x3[np.abs(x3[:, 1:]).max(1) < STEEPEST]
                X, dof = np.concatenate([X, x3]), np.concatenate([dof, np.full(len(x3), 3)])
            r = (m.d - X @ at.T) / (3 * s)
            ok = real(np.abs(r) < 1, 1, 2 * n)
            if n > 3:
                ok = np.where(dof == 1, ok, real(np.abs(r) < 1, 3, n * (n - 1) * (n - 2) / 6))
            if not ok.any():
                return None
            near = np.exp(-(at[:, 1] ** 2 + at[:, 2] ** 2) / (2 * (WINDOW / 3) ** 2)) + 1e-9
            x = X[np.argmax(np.where(ok, np.maximum(1 - r ** 2, 0) @ near, -1.0))]
        weak = np.diag([0.0, 1.0, 1.0])                               # a lean of a pixel a pixel, one sigma
        for _ in range(10):
            w = 1.0 / (1.0 + ((m.d - at @ x) / (LOSS * s)) ** 2) / s ** 2
            A = np.linalg.inv((at * w[:, None]).T @ at + weak)
            x = A @ ((at * w[:, None]).T @ m.d)
        on = np.abs(m.d - at @ x) < 3 * s
        if not real(on, 1, 2 * n):
            return None
        # windows that overlap share their noise: two Gaussian tapers a distance r apart correlate as exp(-r^2 / 4 sigma^2)
        r2 = (m.u[:, None] - m.u) ** 2 + (m.v[:, None] - m.v) ** 2
        c = A @ (at * w[:, None]).T * s
        return x, c @ np.exp(-r2 / (4 * (SIGMA_IN_WINDOW * WINDOW) ** 2)) @ c.T, on

    def carry(self, a, b, p, start=None):
        """Where the things at straightened pixels p (N, 2) of look a are in
        look b, NaN where they are lost.  start: where to begin looking, if
        that is known to a few pixels."""
        small = lambda q: (np.asarray(q, float).reshape(-1, 2) / self.k - 0.5).astype(np.float32)[:, None]
        q0 = small(p)
        if not len(q0):
            return np.zeros((0, 2))
        go = lambda a, b, q0, q1: cv2.calcOpticalFlowPyrLK(a.small, b.small, q0, q1.copy(), winSize=(15, 15), maxLevel=4 if start is None else 1,
                                                          flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        q, ok, _ = go(a, b, q0, q0 if start is None else small(start))
        back, ok2, _ = go(b, a, q, q if start is None else q0)
        h, w = b.small.shape
        q = q[:, 0].astype(float)
        good = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm(back[:, 0] - q0[:, 0], axis=1) < 1.0) & (q > 2).all(1) & (q < [w - 3, h - 3]).all(1)
        return np.where(good[:, None], (q + 0.5) * self.k, np.nan)
