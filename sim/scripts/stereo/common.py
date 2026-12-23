"""What the stereo suites share: how a check is reported, a camera that has
drifted from its bench calibration, and a walk with it through a rendered
place."""
import multiprocessing as mp
import os
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
    os.environ.setdefault(_k, "1")            # the suites split work over processes; threads inside only collide
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import cv2
import numpy as np

from batline.rig.lens import Lens, rodrigues
from stereo import drift, match, rig as rigs, scene, tracks
from stereo.field import bench, board, guide

cv2.setNumThreads(1)
WORKERS = max(1, min(4, os.cpu_count() or 1))


class Report:
    """The repo's way of saying what was checked: a line each, the reason
    when one fails (or always, with -v), and a count at the end."""

    def __init__(self, name):
        self.name, self.rows, self.t0 = name, [], time.time()
        self.verbose = "-v" in sys.argv

    def __call__(self, what, ok, detail=""):
        self.rows.append(bool(ok))
        print("  %s %s%s" % ("ok  " if ok else "FAIL", what, ("  [%s]" % detail) if detail and (self.verbose or not ok) else ""), flush=True)

    def done(self):
        bad = self.rows.count(False)
        print("%s: %d checks, %d failed, %.0f s" % (self.name, len(self.rows), bad, time.time() - self.t0))
        return 1 if bad else 0


def parallel(fn, jobs):
    """fn over jobs in processes, results in order."""
    with mp.Pool(min(WORKERS, max(1, len(jobs)))) as p:
        return p.map(fn, jobs, chunksize=1)


# ================================================================ THE CAMERA
# Camera Module 2 read out in twos, the size its lens is counted on to
# resolve, with a small lens's sort of barrel distortion.
W, H, F = 1640, 1232, 1357.0
DISTORTION = dict(k1=0.16, k2=-0.36, k3=0.15)
BASELINE = 0.95


def lens(rng, blur=0.0):
    """One module as it comes: no two alike."""
    fx = F * (1 + rng.normal(0, 0.01))
    return Lens(W, H, fx, fx * (1 + rng.normal(0, bench.PIXELS)), W / 2 + rng.normal(0, 12), H / 2 + rng.normal(0, 12),
                DISTORTION["k1"] + rng.normal(0, 0.01), DISTORTION["k2"] + rng.normal(0, 0.02), DISTORTION["k3"],
                rng.normal(0, 4e-4), rng.normal(0, 4e-4))


def camera(seed, how=drift.Drift(), crooked=0.008):
    """(as it stands, as the bench left it): two modules glued on by hand,
    then one draw of every movement drift.py allows.  crooked: rad, 1 sigma of
    how one faces against the other, each way."""
    rng = np.random.default_rng(seed)
    bench = rigs.StereoRig(lens(rng), lens(rng), rodrigues(rng.normal(0, crooked, 3)),
                           np.array([BASELINE, rng.normal(0, 0.002), rng.normal(0, 0.002)]))
    return drift.drifted(bench, how, rng), bench


BOARD = board.BOARD
SQUARE = board.drawing("A3")[1] / 1e3      # m: the chessboard as `python3 -m stereo.field board` prints it


def anyhow(rng, near):
    """(the board's middle, its turn) in front of a camera, as someone waves it
    about: a third of the picture across to most of it, or a couple of metres
    off; anywhere in the picture; leaning up to 50 degrees any way."""
    z = BOARD[0] * SQUARE * F / (W * rng.uniform(0.35, 0.8)) if near else rng.uniform(1.6, 2.8)
    way, lean = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(0, 50))
    x, y = rng.uniform(-0.6, 0.6), rng.uniform(-0.45, 0.45)
    return np.array([x * z, y * z, z]), rodrigues([lean * np.cos(way), lean * np.sin(way), 0]) @ rodrigues([0, 0, rng.normal(0, 0.1)])


READOUT_S = 0.0239                   # a Camera Module 2 read out in twos, first line to last
# How a board is held: leant on something, with the elbows in, at arm's length.  1 sigma each way: mm and degrees of swaying
# at up to 2 Hz, mm and degrees of trembling at 8 to 12, and mm that its edges bend from one place to the next
RESTED, FIRM, FREE = (0.1, 0.01, 0.0, 0.0, 0.1), (0.5, 0.1, 0.03, 0.005, 0.3), (2.0, 0.3, 0.08, 0.015, 1.0)


def in_hands(obj, pos, turn, rng, how):
    """Where the board's corners are at a time, s, as a function of it: its
    middle meant to be at `pos` and turned by `turn`, held as `how` says."""
    size = np.repeat([how[:2], how[2:4]], (8, 4), axis=0) * np.sqrt(2 / np.repeat([8, 4], (8, 4)))[:, None]      # eight sways and four tremors
    a = np.repeat(size * [1e-3, np.pi / 180], 3, axis=1) * rng.rayleigh(np.sqrt(0.5), (12, 6))
    f, at = np.concatenate([rng.uniform(0.1, 2, (8, 6)), rng.uniform(8, 12, (4, 6))]), rng.uniform(0, 2 * np.pi, (12, 6))
    x, y = (obj[:, :2] / np.abs(obj[:, 0]).max()).T
    bend = np.stack([x * x, x * y, y * y, 0.2 * x ** 3, 0.2 * x * x * y], 1) @ rng.normal(0, 1e-3 * how[4], 5)          # and not all of it as bench.py thinks
    X = (obj + bend[:, None] * [0, 0, 1]) @ turn.T

    def where(t):
        off = (a * np.sin(2 * np.pi * f * t + at)).sum(0)
        return X @ rodrigues(off[3:]).T + pos + off[:3]
    return where


def held_up(rig, rng, obj, corner_px=0.05, how=RESTED, most=2000):
    """The board waved about before the pair until guide.py has all it asks
    for, corners and no pictures: someone holds it somewhere until a picture
    is taken, or for four seconds, and tries another place.  obj: `corners`.
    Returns (the Guide, for each it kept: (stage, middle, turn))."""
    g, poses, now = guide.Guide("", SQUARE), [], 0.0
    g.size, g.readout_s = (W, H), READOUT_S
    for _ in range(most):
        stage = g.stage
        if stage is None:
            break
        pos, turn = anyhow(rng, stage != "both")
        board, n, now = in_hands(obj, pos, turn, rng, how), g.kept, now + 1.0
        put = {"both": lambda X: X + [BASELINE / 2, 0, 0], "L": lambda X: X, "R": lambda X: X @ rig.R + rig.b}[stage]
        for _ in range(12):
            c = as_seen(rig, lambda t: put(board(now + t)), rng, corner_px)
            g.judge({s: q for s, q in c.items() if stage in ("both", s)}, now)
            if g.word != "moving":
                break
            now += 0.33
        if g.kept > n:
            poses.append((stage, pos, turn))
    return g, poses


PER_MM, STRIPS = 2, 24               # texels of the sheet, and the flat strips a bent one is drawn as


def sheet(pos, turn, bow=0.0):
    """The printed page, held with its middle at `pos` and turned, as things
    for scene.py.  bow: m, how far the middle of the chessboard stands out
    towards its back from the first and last of its corners, the page bent
    along like a tile."""
    (across, down), a, black = board.drawing("A3")
    im = np.full((1025, 1025), 0.9, np.float32)
    x0, y0 = 512 - PER_MM * across // 2, 512 - PER_MM * down // 2
    for x, y, w, h in black:
        i, j = y0 + round(PER_MM * y), x0 + round(PER_MM * x)
        im[i:i + PER_MM * h, j:j + PER_MM * w] = 0.05
    tex, half = scene.Texture(im), (BOARD[0] - 1) / 2 * SQUARE
    x = np.linspace(-0.5, 0.5, (STRIPS if bow else 1) + 1) * across / 1e3
    z = bow * (1 - (x / half) ** 2)
    long = np.hypot(np.diff(x), np.diff(z))
    along = np.concatenate([[0], np.cumsum(long)])                       # on the paper, which bends and does not stretch
    along -= along[-1] / 2
    out = []
    for k, w in enumerate(long):
        r = np.array([x[k + 1] - x[k], 0, z[k + 1] - z[k]]) / w
        mid = np.array([x[k] + x[k + 1], 0, z[k] + z[k + 1]]) / 2
        out.append(scene.Board(pos + turn @ mid, turn @ r, turn[:, 1], w + 1e-4, down / 1e3, tex, 1e3 * PER_MM,
                               (511.5 + 1e3 * PER_MM * (along[k] + along[k + 1]) / 2, 511.5)))
    return out


def sheet_shot(job):
    """A pair's pictures of the page, with one of them left dark unless both
    are asked for.  job: (rig, stage, middle, turn, bow, noise seed, Sensor
    or None), stage and pose as `held_up` has them."""
    rig, stage, pos, turn, bow, seed, sensor = job
    if stage == "both":
        return scene.shoot(scene.Scene(sheet(pos + [BASELINE / 2, 0, 0], turn, bow), sky=0.35), rig, sensor=sensor, seed=seed)
    lens = rig.left if stage == "L" else rig.right
    im = scene.Scene(sheet(pos, turn, bow), sky=0.35).render(lens, np.eye(3), np.zeros(3), sensor, seed=seed)
    return (im, np.zeros_like(im)) if stage == "L" else (np.zeros_like(im), im)


def corners(bow=0.0, stretch=0.0, twist=0.0):
    """(54, 3) m: where the board's corners really are on it.  bow, twist: m,
    how far the middle stands proud of the ends, and a corner of its
    neighbours; stretch: how much too long it was printed."""
    X = bench.flat(BOARD, SQUARE).astype(float)
    X -= X.mean(0)
    x, y = (X[:, :2] / np.abs(X[:, :2]).max(0)).T
    X[:, 0] *= 1 + stretch
    X[:, 2] = bow * (1 - x ** 2) + twist * x * y
    return X


def as_seen(rig, X, rng, corner_px=0.05):
    """{side: the corners in that camera's picture as cv2 counts pixels, or
    None where they are not all in it}.  X: in the left camera's frame, or a
    function that gives that t seconds after the first line is read out."""
    out, moves = {}, callable(X)
    at = [X(k * READOUT_S / 2) for k in range(3)] if moves else [X]
    for side, lens in (("L", rig.left), ("R", rig.right)):
        out[side], p = None, []
        for Q in at if side == "L" else [(Q - rig.b) @ rig.R.T for Q in at]:
            if (Q[:, 2] > 0.1).all():
                p.append(np.stack(lens.pixel(Q[:, 0] / Q[:, 2], Q[:, 1] / Q[:, 2]), 1) - 0.5)
        if len(p) == len(at) and (p[0] > 10).all() and (p[0] < np.array([W, H]) - 10).all():
            if moves:                                              # each corner when its line is read: a parabola through first, middle and last
                w = p[0][:, 1:] / H
                p[0] = p[0] * (1 - w) * (1 - 2 * w) + 4 * p[1] * w * (1 - w) + p[2] * w * (2 * w - 1)
            out[side] = (p[0] + rng.normal(0, corner_px, p[0].shape)).astype(np.float32)
    return out


def lens_error(got, true):
    """px, rms over the picture: what is wrong with a lens once it points where
    it likes, which is the part of it that walking has to mend."""
    u, v = (g.ravel() for g in np.meshgrid((np.arange(12) + 0.5) / 12 * W, (np.arange(9) + 0.5) / 9 * H))
    (x, y), (X, Y) = got.ray(u, v), true.ray(u, v)
    turn = np.concatenate([np.stack([X * Y, -(1 + X * X), Y], 1), np.stack([1 + Y * Y, -X * Y, -X], 1)])
    e = np.r_[x - X, y - Y]
    e = e - turn @ np.linalg.lstsq(turn, e, rcond=None)[0]
    return F * float(np.sqrt((e ** 2).sum() / len(u)))


def benched(seed, corner_px=0.05):
    """(as it stands, as a chessboard said it was): the pair of `camera`,
    calibrated from corners read to corner_px instead of taken as known, and
    then moved."""
    truth, built = camera(seed)
    return truth, held_up(built, np.random.default_rng(5000 + seed), corners(), corner_px)[0].rig(np.linalg.norm(built.bench_b))


def step(k, stride=0.9, sway=(0.6, 2.0, 1.0)):
    """Where a person holding the camera is after k steps: forward, a little
    across, a hand's height up and down, turned by a few degrees."""
    a = np.radians(np.array(sway) * [np.sin(1.9 * k), np.sin(1.3 * k + 0.4), np.sin(2.3 * k)]) if k else np.zeros(3)
    return scene.Motion(rodrigues(a), np.array([0.1 * k * stride, 0.03 * np.sin(2.0 * k), k * stride]))


_PLACES = {}


def place(seed):
    if seed not in _PLACES:
        _PLACES[seed] = scene.place(seed)
    return _PLACES[seed]


def shot(job):
    """(left, right) raw pictures.  job: (scene seed, rig, Motion, noise
    seed, Sensor or None)."""
    where, rig, motion, seed, sensor = job
    return scene.shoot(place(where), rig, motion, sensor, seed=seed)


def true_errors(place_seed, truth, belief, pair, motion, d_max=240.0, n=3000):
    """Match the pair as `belief` rectifies it and compare with the scene:
    (range m, disparity error px, matches)."""
    L, R = tracks.rectify(belief, *pair)
    c = match.corners(L, n)
    m = match.match(L, R, c[:, 0], c[:, 1], d_max)
    Z = scene.true_range(place(place_seed), truth, belief, m.u, m.v, motion)
    ok = m.good() & np.isfinite(Z)
    m, Z = m.take(ok), Z[ok]
    return Z, m.d - belief.disparity(Z), m


def spread(x):
    """1 sigma by the median deviation: an occlusion edge is not noise."""
    x = np.asarray(x)
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))
