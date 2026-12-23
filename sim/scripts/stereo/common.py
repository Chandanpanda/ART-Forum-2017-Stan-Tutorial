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
from stereo.field import bench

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
    return Lens(W, H, fx, fx * (1 + rng.normal(0, 1e-3)), W / 2 + rng.normal(0, 12), H / 2 + rng.normal(0, 12),
                DISTORTION["k1"] + rng.normal(0, 0.01), DISTORTION["k2"] + rng.normal(0, 0.02), DISTORTION["k3"],
                rng.normal(0, 4e-4), rng.normal(0, 4e-4))


def camera(seed, how=drift.Drift()):
    """(as it stands, as the bench left it): two modules glued on by hand,
    then one draw of every movement drift.py allows."""
    rng = np.random.default_rng(seed)
    bench = rigs.StereoRig(lens(rng), lens(rng), rodrigues(rng.normal(0, 0.008, 3)),
                           np.array([BASELINE, rng.normal(0, 0.002), rng.normal(0, 0.002)]))
    return drift.drifted(bench, how, rng), bench


BOARD, SQUARE = (9, 6), 0.040            # the chessboard: inner corners, m; A3


def board_poses(rng):
    """How it is held up: near and leaning for each lens on its own, into the
    corners; further off for the two together.  (which cameras, the board's
    middle in front of them, its turn.)"""
    out = []
    for side in "LR":
        for k in range(9):
            z = rng.uniform(0.42, 0.62)
            x, y = ((k % 3) - 1) * 0.26 * z, ((k // 3) - 1) * 0.17 * z
            out.append((side, np.array([x, y, z]), np.radians(rng.uniform(-28, 28, 3) * [1, 1, 0.4])))
    for k in range(5):
        z = rng.uniform(1.9, 2.4)
        out.append(("B", np.array([0.47 + rng.uniform(-0.2, 0.2), rng.uniform(-0.3, 0.3), z]),
                    np.radians(rng.uniform(-22, 22, 3) * [1, 1, 0.4])))
    return out


def benched(seed, corner_px=0.05):
    """(as it stands, as a chessboard said it was): the pair of `camera`,
    calibrated from corners read to corner_px instead of taken as known, and
    then moved."""
    truth, built = camera(seed)
    rng = np.random.default_rng(5000 + seed)
    obj = bench.flat(BOARD, SQUARE).astype(float)
    obj -= obj.mean(0)
    seen = {"L": [], "R": []}
    for which, pos, turn in board_poses(rng):
        X = obj @ rodrigues(turn).T + pos
        if which == "R":                                       # said in the right camera's own frame
            X = X @ built.R + built.b
        for side, lens, Q in (("L", built.left, X), ("R", built.right, (X - built.b) @ built.R.T)):
            p = np.stack(lens.pixel(Q[:, 0] / Q[:, 2], Q[:, 1] / Q[:, 2]), 1) - 0.5 + rng.normal(0, corner_px, (len(Q), 2))
            whole = (Q[:, 2] > 0.1).all() and (p > 10).all() and (p < np.array([W, H]) - 10).all()
            seen[side].append(p.astype(np.float32) if whole else None)
    return truth, bench.from_corners(seen, (W, H), BOARD, SQUARE, np.linalg.norm(built.bench_b))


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
