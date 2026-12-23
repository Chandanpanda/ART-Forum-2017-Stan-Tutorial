"""What is done with a folder of pairs and a calibration.

Each of these returns numbers and takes a `say` for the words, so that
check_field can hold them to rendered pictures and __main__ can print.
"""
from dataclasses import dataclass

import numpy as np

from .. import bundle, drift, match, tracks
from ..bundle import CALIBRATION_FLOOR_PX, Tracks
from ..match import MATCH_PX

NEAREST = 3.0             # m, the nearest thing worth matching unless told otherwise


def d_max(rig, nearest=NEAREST):
    """px, the disparity to search to; never more than half the picture,
    beyond which the two cameras hardly share anything."""
    return float(min(rig.disparity(nearest), rig.size[0] / 2.0))


def like(rig, im):
    """The rig for pictures of this size: the sensor read out in twos, or a
    picture shrunk, is the same camera with everything divided."""
    k = rig.size[0] / im.shape[1]
    if (rig.size[1], rig.size[0]) == im.shape:
        return rig
    if abs(rig.size[1] / im.shape[0] / k - 1) > 1e-3:
        raise ValueError("the calibration is for %d x %d pictures and these are %d x %d" % (rig.size + im.shape[::-1]))
    return rig.scaled(1.0 / k)


def recalibrate(rig, pairs, nearest=NEAREST, moves=drift.Drift(), say=lambda s: None):
    """Walk: the pairs are of one place from several spots.  Returns a
    bundle.Solution; `trusted` says whether to use it."""
    first = pairs[0].read()
    rig = like(rig, first[0])
    prior, dm = drift.prior(rig, moves), d_max(rig, nearest)
    start = tracks.level(rig, *first, prior, dm)
    tk, maps = tracks.Tracker(start, dm), start.maps()
    for k, p in enumerate(pairs):
        tk.add(*tracks.rectify(start, *(first if k == 0 else p.read()), maps))
        say("%s  %d points" % (p.name, int(tk.frames[-1][2].sum())))
    return bundle.calibrate(tk.tracks(), start, prior)


def trusted(sol, need_px=CALIBRATION_FLOOR_PX):
    """(yes or no, why): the residuals are what the noise explains, the
    camera is where drifting can have taken it, and the answer is known at
    least as well as the method was ever measured to be."""
    if sol.scale > bundle.SCALE_TRUST:
        return False, "the points disagree %.1f times more than in a sharp picture of a still place: something large was " \
                      "moving, or the pictures are soft (--shrink 2) or blurred" % sol.scale
    if sol.pull > bundle.chi_square(len(sol.rig.c)):
        return False, "the camera is further from its bench calibration than drifting takes one: calibrate it on the bench again"
    s = sol.sigma_px()
    if s > need_px * 1.5:
        return False, "still uncertain by %.2f px: walk further, or where there is more to see close by" % s
    return True, "known to %.2f px" % s


def from_known(rig, pair, known, nearest=NEAREST, moves=drift.Drift(), n=2000):
    """One pair and one or more known distances.  known: [(u, v, range m,
    1 sigma m)], u and v in the LEFT picture as it was taken, the range from
    the left lens along the line of sight, which is what a laser reads."""
    L, R = pair.read()
    rig = like(rig, L)
    prior, dm = drift.prior(rig, moves), d_max(rig, nearest)
    start = tracks.level(rig, L, R, prior, dm)
    Lr, Rr = tracks.rectify(start, L, R)
    surface = match.coarse(Lr, Rr, dm)
    c = match.corners(Lr, n, 16)
    x, y = start.left.ray(*np.array([k[:2] for k in known], float).T)
    r = np.stack([x, y, np.ones_like(x)], 1) @ start.rectification().T
    spot = np.stack(start.pix(r[:, 0] / r[:, 2], r[:, 1] / r[:, 2]), 1)
    p = np.concatenate([spot, c])
    m = match.match(Lr, Rr, p[:, 0], p[:, 1], surface=surface)
    good = m.good()
    if not good[:len(known)].all():
        k = int(np.where(~good[:len(known)])[0][0])
        raise ValueError("the point at %.0f, %.0f has nothing to match on: choose an edge or a corner on it" % tuple(known[k][:2]))
    obs = np.stack(start.to_raw(*start.norm(m.u, m.v), *start.norm(m.u - m.d, m.v + m.e)), 1)
    sig = np.full(obs.shape, tracks.FOLLOW_SIGMA_PX)
    sig[:, 2:] = np.hypot(tracks.STEREO_FLOOR_PX, np.where(good, m.sigma, 1.0))[:, None]
    rho, rs = np.full(len(p), np.nan), np.full(len(p), np.nan)
    for k, (_, _, dist, sd) in enumerate(known):
        along = 1.0 / np.sqrt(x[k] ** 2 + y[k] ** 2 + 1.0)            # the axis's share of the line of sight
        rho[k], rs[k] = 1.0 / (dist * along), sd / (dist ** 2 * along)
    t = Tracks(obs[:, None], sig[:, None], rho, rs).take(good)
    return bundle.calibrate(t, start, prior)


@dataclass
class Ranges:
    u:       np.ndarray            # rectified left picture
    v:       np.ndarray
    range_m: np.ndarray            # from the left lens along the line of sight
    sigma_m: np.ndarray            # of one reading: matching and calibration
    picture: np.ndarray            # the rectified left picture they are in


def measure(rig, pair, at=None, nearest=NEAREST, n=4000):
    """Ranges at raw left pixels `at` [(u, v)], or wherever there is
    something to match."""
    L, R = pair.read()
    rig = like(rig, L)
    Lr, Rr = tracks.rectify(rig, L, R)
    if at is None:
        c = match.corners(Lr, n, 12)
    else:
        x, y = rig.left.ray(*np.array(at, float).T)
        r = np.stack([x, y, np.ones_like(x)], 1) @ rig.rectification().T
        c = np.stack(rig.pix(r[:, 0] / r[:, 2], r[:, 1] / r[:, 2]), 1)
    m = match.match(Lr, Rr, c[:, 0], c[:, 1], d_max(rig, nearest))
    good = m.good() & (m.d > 0.5)
    if at is None:
        m = m.take(good)
        good = np.ones(len(m.u), bool)
    d = np.where(good, m.d, np.nan)
    px = np.sqrt(np.maximum(m.sigma, MATCH_PX) ** 2 + CALIBRATION_FLOOR_PX ** 2 + rig.calibration_sigma_px(m.u, m.v, m.d) ** 2)
    x, y = rig.norm(m.u, m.v)
    slant = np.sqrt(x ** 2 + y ** 2 + 1.0)
    Z = rig.range(d)
    return Ranges(m.u, m.v, Z * slant, Z / d * px * slant, Lr)


def neighbours_scatter(m, radius, least=8):
    """px, 1 sigma: how far matches lie from the plane through their own
    neighbours, median over all of them.  Most of any view is smooth, so the
    median is the matcher's and not the scenery's."""
    out = []
    p = np.stack([m.u, m.v], 1)
    for i in range(len(p)):
        k = np.where(np.abs(p - p[i]).max(1) < radius)[0]
        k = k[k != i]
        if len(k) < least:
            continue
        A = np.stack([np.ones(len(k)), *(p[k] - p[i]).T], 1)
        w = np.ones(len(k))
        for _ in range(4):                          # an edge among them is not followed
            c = np.linalg.lstsq(A * w[:, None], m.d[k] * w, rcond=None)[0]
            w = 1.0 / np.sqrt(1.0 + ((m.d[k] - A @ c) / 0.5) ** 2)
        h = np.linalg.inv((A * w[:, None] ** 2).T @ A)[0, 0]
        out.append((m.d[i] - c[0]) / np.sqrt(1.0 + h))
    if len(out) < 30:
        raise ValueError("only %d matches have enough neighbours: a wall or a wood fills the picture better" % len(out))
    return 1.4826 * float(np.median(np.abs(out))), len(out)


def sharpness(rig, pair, nearest=NEAREST, sizes=(1, 2, 3, 4), n=6000):
    """{picture width: (scatter px, scatter urad)}: the same view matched at
    its full size and shrunk.  Where shrinking stops costing accuracy is what
    the lens really resolves (parts.Camera.sharp_W)."""
    L, R = pair.read()
    rig = like(rig, L)
    Lr, Rr = tracks.rectify(rig, L, R)
    out = {}
    for s in sizes:
        l, r = match.shrink(Lr, s), match.shrink(Rr, s)
        c = match.corners(l, n // s, 8)
        m = match.match(l, r, c[:, 0], c[:, 1], d_max(rig, nearest) / s)
        m = m.take(m.good())
        px, _ = neighbours_scatter(m, 45)
        out[l.shape[1]] = (px, px * s / rig.f * 1e6)
    return out


@dataclass
class Moved:
    """What moved since the first pair, px of the pictures as taken: the
    median over all points.  `apart` is right minus left: what a warm-up does
    to the calibration.  Its first component is a disparity error."""
    t:     float
    temp:  float
    left:  tuple
    right: tuple

    @property
    def apart(self):
        return self.right[0] - self.left[0], self.right[1] - self.left[1]


def drift_log(pairs, n=1500, say=lambda s: None):
    """[Moved] for every pair of a scene in which nothing moves, cameras
    included.  No calibration goes in: each picture is only compared with the
    first of its own camera."""
    first = pairs[0].read()
    at = [match.corners(im, n, 20) - 0.5 for im in first]
    ref = [np.round(a) for a in at]
    last = [r.astype(float) for r in ref]
    out = []
    for i, p in enumerate(pairs):
        shift = []
        for k, im in enumerate(p.read()):
            q, ncc, _, moved = match.align(first[k], im, ref[k], last[k])
            ok = (ncc > 0.9) & (moved < 3.0)
            if ok.sum() < bundle.MIN_POINTS:
                raise ValueError("%s: the scene is no longer the one it started with" % p.name)
            s = np.median((q - ref[k])[ok], axis=0)
            last[k] = ref[k] + s                      # the next one starts from where this one went
            shift.append(tuple(float(v) for v in s))
        T = [p.meta[k] for k in ("temp_L", "temp_R") if p.meta.get(k) is not None]
        out.append(Moved(float(p.meta.get("t", i)), float(np.mean(T)) if T else float("nan"), *shift))
        say("%s  %5.1f C  left %+.2f %+.2f  right %+.2f %+.2f  apart %+.3f %+.3f px" % (
            (p.name, out[-1].temp) + out[-1].left + out[-1].right + out[-1].apart))
    return out


def per_kelvin(log):
    """{what: px per K}, by least squares, or None if the temperature did not
    move enough to say (2 K)."""
    T = np.array([m.temp for m in log])
    if len(log) < 3 or not np.isfinite(T).all() or np.ptp(T) < 2.0:
        return None
    A = np.stack([T - T.mean(), np.ones(len(T))], 1)
    fit = lambda y: float(np.linalg.lstsq(A, np.array(y), rcond=None)[0][0])
    return {"left, sideways": fit([m.left[0] for m in log]), "left, up and down": fit([m.left[1] for m in log]),
            "apart, sideways": fit([m.apart[0] for m in log]), "apart, up and down": fit([m.apart[1] for m in log])}
