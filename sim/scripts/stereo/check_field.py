"""The field tools, on rendered pictures: everything that will be done with a
real camera, rehearsed with one whose every number is known.

    python3 sim/scripts/stereo/check_field.py [-v]

   1  bench: from pictures of a chessboard, near for each lens and further
      off for the pair, the two lenses and their pose come back close enough
      for `walk` to finish from there
   2  walk: from that rig.json, five pairs a step apart, the disparity error
      far off is under the floor the budget quotes, and the tool says it is
      good.  Must fail: the same with only one lens calibrated on the bench
      and the other left at its nominal numbers
   3  known: one pair and one distance bring the same camera to within what
      the tool states
   4  measure: ranges at given points are right within their stated errors
   5  sharp: a lens that resolves every pixel and one that resolves every
      second are told apart
   6  drift: a rig that turns by a known amount between pairs is read to a
      few hundredths of a pixel, with no calibration at all
   7  the command line runs the same on a folder, and refuses in words
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace

from common import BOARD, F, Report, SQUARE, W, board_poses, camera, np, parallel, place, rodrigues, shot, step
from batline.rig.lens import angle_between
from stereo import rig as rigs, scene
from stereo.field import bench, pairs, tasks

check = Report("check_field")
SEED = 3


# ================================================================= RENDERING
def chessboard():
    """The board as a texture: a texel is half a millimetre."""
    per = 80
    t = np.full((1025, 1025), 0.9, np.float32)
    x0, y0 = 512 - per * (BOARD[0] + 1) // 2, 512 - per * (BOARD[1] + 1) // 2
    for i in range(BOARD[1] + 1):
        for j in range(BOARD[0] + 1):
            if (i + j) % 2:
                t[y0 + i * per:y0 + (i + 1) * per, x0 + j * per:x0 + (j + 1) * per] = 0.05
    return scene.Texture(t), per / SQUARE


def board_shot(job):
    """One camera's picture of the board, held at a pose in its own frame, or
    of the pair's in the left's."""
    rig, side, pos, turn, seed = job
    tex, per_m = chessboard()
    T = rodrigues(turn)
    if side == "R":                                    # the pose was given in the right camera's own frame
        T, pos = rig.R.T @ T, rig.R.T @ pos + rig.b
    s = scene.Scene([scene.Board(pos, T[:, 0], T[:, 1], (BOARD[0] + 2) * SQUARE, (BOARD[1] + 2) * SQUARE, tex, per_m, (512.0, 512.0))], sky=0.35)
    if side in "LR":
        lens, R, C = (rig.left, np.eye(3), np.zeros(3)) if side == "L" else (rig.right, rig.R, rig.b)
        im = s.render(lens, R, C, seed=seed)
        blank = np.zeros_like(im)
        return (im, blank) if side == "L" else (blank, im)
    return scene.shoot(s, rig, seed=seed)


def render(job):
    kind, j = job
    return board_shot(j) if kind == "board" else shot(j)


def save_all(folder, shots, meta=lambda k: {}):
    for k, (L, R) in enumerate(shots):
        pairs.save(folder, k, L, R, meta(k))


def far_error(truth, belief, Z=100.0):
    """px at range Z, worst across the middle of the picture."""
    x = np.array([-0.45, -0.2, 0.0, 0.2, 0.45])
    return rigs.misread(truth, belief, np.stack([x * Z, 0 * x, np.full(5, Z)], 1))[0]


def solving(job):
    """One of the slow tasks, in a process of its own."""
    what, rig, folder = job
    ps = pairs.load(folder)
    try:
        if what == "walk":
            return tasks.recalibrate(rig, ps)
        if what == "nominal":
            half = replace(rig, bench_right=replace(rig.bench_right, fx=F * 1.02, fy=F * 1.02, k1=0.0, k2=0.0, k3=0.0))
            return tasks.recalibrate(half, ps)
        if what == "one pair":
            return tasks.recalibrate(rig, ps[:1])
        if what == "drift":
            return tasks.drift_log(ps)
        return tasks.sharpness(rig, ps[int(what)], sizes=(1, 2))
    except ValueError as e:
        return e


def command(args):
    sim = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    return subprocess.run([sys.executable, "-m", "stereo.field", *args], cwd=sim, capture_output=True, text=True)


def main():
    rng = np.random.default_rng(SEED)
    truth, built = camera(SEED)
    tmp = tempfile.mkdtemp(prefix="stereo_field_")
    at = lambda n: os.path.join(tmp, n)

    # everything there is to render, at once
    boards = [(built, side, pos, turn, 100 + k) for k, (side, pos, turn) in enumerate(board_poses(rng))]
    motions = [step(k) for k in range(5)]
    walks = [(SEED, truth, m, 10 * k, None) for k, m in enumerate(motions)]
    yaws = np.array([0.0, 0.3e-3, 0.8e-3])
    warm = [truth.moved(truth.c + np.eye(rigs.NC)[1] * y) for y in yaws]
    drifts = [(SEED, r, motions[0], 300 + k, None) for k, r in enumerate(warm)]
    lenses = [(SEED, truth, motions[2], 400, scene.Sensor(blur_px=b)) for b in (0.45, 1.6)]
    shots = parallel(render, [("board", j) for j in boards] + [("view", j) for j in walks + drifts + lenses])
    n = len(boards)
    save_all(at("board"), shots[:n])
    save_all(at("walk"), shots[n:n + 5])
    save_all(at("drift"), shots[n + 5:n + 8], lambda k: dict(t=600.0 * k, temp_L=25.0 + 4 * k, temp_R=26.0 + 4 * k))
    save_all(at("sharp"), shots[n + 8:])

    # 1 ----------------------------------------------------------------- bench
    said = []
    got = bench.calibrate(pairs.load(at("board")), BOARD, SQUARE, np.linalg.norm(built.bench_b), say=said.append)
    f_err = [abs(getattr(got, s).fx / getattr(built, s).fx - 1) for s in ("bench_left", "bench_right")]
    check("bench: both focal lengths within 0.3% (1)", max(f_err) < 3e-3, "%s; %s" % (np.round(f_err, 5), said[-1]))
    turn = np.radians(angle_between(got.bench_R, built.bench_R))
    check("bench: the pair's pose within what walk is told to look for (1)", turn < bench.POSE_RAD, "%.2f mrad" % (1e3 * turn))
    with open(at("rig.json"), "w") as f:
        json.dump(got.to_dict(), f)

    sol, nominal, alone, log, crisp, soft = parallel(solving, [
        ("walk", got, at("walk")), ("nominal", got, at("walk")), ("one pair", got, at("walk")), ("drift", got, at("drift")),
        ("0", truth, at("sharp")), ("1", truth, at("sharp"))])

    # 2 ------------------------------------------------------------------ walk
    e0, e = far_error(truth, got), far_error(truth, sol.rig)
    ok, why = tasks.trusted(sol)
    check("walk: at 100 m the error goes under the budget's floor (2)", np.abs(e).max() < tasks.CALIBRATION_FLOOR_PX,
          "%s px before, %s after; stated %.3f; %d points, %.1f m" % (e0.round(2), e.round(3), sol.sigma_px(), len(sol.used), sol.moved))
    check("walk: and the tool says so (2)", ok, why)
    good, why = (False, str(nominal)) if isinstance(nominal, ValueError) else tasks.trusted(nominal)
    check("must fail: one lens never calibrated (2)", not good, why)

    # 3 ----------------------------------------------------------------- known
    p = pairs.load(at("walk"))[0]
    r = tasks.measure(sol.rig, p)
    x, y = sol.rig.norm(r.u, r.v)
    dist = scene.true_range(place(SEED), truth, sol.rig, r.u, r.v, motions[0]) * np.sqrt(x ** 2 + y ** 2 + 1)      # along the line of sight
    raw = np.stack(sol.rig.to_raw(x, y, x, y)[:2], 1)
    k = int(np.argmin(np.where(np.isfinite(dist), np.abs(dist - 150.0), np.inf)))
    one = tasks.from_known(got, p, [(*raw[k], dist[k], 0.005 * dist[k])])
    e1 = far_error(truth, one.rig)
    check("known: one distance of %.0f m leaves an error within three of the stated sigma (3)" % dist[k],
          np.abs(e1).max() < 3 * one.sigma_px(), "%s px, stated %.2f" % (e1.round(2), one.sigma_px()))
    check("known: and tells the camera five times more than one pair on its own (3)", one.sigma_px() < alone.sigma_px() / 5,
          "%.2f px against %.2f" % (one.sigma_px(), alone.sigma_px()))

    # 4 --------------------------------------------------------------- measure
    ok = np.isfinite(dist)
    z = (r.range_m - dist)[ok] / r.sigma_m[ok]
    check("measure: two in three or more of the ranges are within their stated error (4)", np.mean(np.abs(z) < 1) > 0.68,
          "%.0f%% of %d; within two: %.0f%%" % (100 * np.mean(np.abs(z) < 1), ok.sum(), 100 * np.mean(np.abs(z) < 2)))
    pick = np.where(ok)[0][np.abs(z) < 3][::60]
    again = tasks.measure(sol.rig, p, [tuple(q) for q in raw[pick]])
    off = np.nanmax(np.abs(again.range_m / r.range_m[pick] - 1))
    check("measure: asked for by its raw pixel, a point reads the same (4)", off < 1e-3, "%.1e over %d" % (off, len(pick)))

    # 5 ----------------------------------------------------------------- sharp
    gain = [d[W // 2][1] / d[W][1] for d in (crisp, soft)]
    check("sharp: a lens that fills every pixel gains more from full size than one that fills every second (5)", gain[0] > 1.3 * gain[1],
          "%.2f and %.2f times; %s" % (gain[0], gain[1], [{k: round(v[0], 3) for k, v in d.items()} for d in (crisp, soft)]))

    # 6 ----------------------------------------------------------------- drift
    # what those turns do to the right picture, over the whole of it
    gx, gy = np.meshgrid(np.linspace(-0.55, 0.55, 23), np.linspace(-0.4, 0.4, 17))
    far = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], 1) * 1e6
    seen = [np.stack(q.right.pixel(*((far - q.b) @ q.R.T).T[:2] / ((far - q.b) @ q.R.T).T[2]), 1) for q in warm]
    want = np.array([np.median((q - seen[0])[:, 0]) for q in seen])
    read = np.array([m.apart[0] for m in log])
    check("drift: turns of 0.3 and 0.8 mrad are read as what they do to the picture, to 0.05 px (6)", np.abs(read - want).max() < 0.05,
          "%s px read, %s true; up and down %.3f" % (read.round(3), want.round(3), log[-1].apart[1]))
    per, slope = tasks.per_kelvin(log), np.polyfit([0, 4, 8], want, 1)[0]
    check("drift: and put against the thermometer (6)", per is not None and abs(per["apart, sideways"] - slope) < 0.01, "%s, true %.3f" % (per, slope))

    # 7 ---------------------------------------------------------- command line
    walk, small, measure, empty = parallel(command, [
        ("walk", at("walk"), "--rig", at("rig.json"), "--out", at("new.json")),
        ("walk", at("walk"), "--rig", at("rig.json"), "--out", at("small.json"), "--shrink", "2"),
        ("measure", at("walk"), "--rig", at("rig.json"), "--out", at("ranges.jpg")), ("walk", tmp, "--rig", at("rig.json"))])
    check("command line: walk writes a calibration (7)", walk.returncode == 0 and "GOOD" in walk.stdout and os.path.exists(at("new.json")),
          (walk.stdout + walk.stderr)[-200:])
    e = np.full(5, np.inf)
    if os.path.exists(at("small.json")):
        with open(at("small.json")) as f:
            e = far_error(truth.scaled(0.5), rigs.StereoRig.from_dict(json.load(f)))
    check("command line: and one for pictures shrunk to half, as good a pixel for a pixel (7)", np.abs(e).max() < tasks.CALIBRATION_FLOOR_PX,
          "%s px of 820 across; %s" % (e.round(3), (small.stdout + small.stderr)[-160:]))
    check("command line: measure writes its picture (7)", measure.returncode == 0 and os.path.exists(at("ranges.jpg")), (measure.stdout + measure.stderr)[-200:])
    check("command line: an empty folder is refused in words (7)", empty.returncode != 0 and "no pairs" in empty.stderr and "Traceback" not in empty.stderr,
          empty.stderr[-200:])
    if "--keep" in sys.argv:
        print("kept in %s" % tmp)
    else:
        shutil.rmtree(tmp)
    return check.done()


if __name__ == "__main__":
    sys.exit(main())
