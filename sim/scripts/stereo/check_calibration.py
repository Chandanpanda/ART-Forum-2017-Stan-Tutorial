"""Calibrating by walking, on rendered pictures: three cameras, each put
together by hand, calibrated on a chessboard and moved since, each carried a
few steps through a place of its own.

    python3 sim/scripts/stereo/check_calibration.py [-v]

   1  standing still for each of five pairs, a step apart: the range error
      far off goes from metres to under the floor the budget quotes, and the
      tool says it may be used
   2  the same without stopping: every line of the picture taken from another
      place, and the two cameras 50 us apart, which is what two of the same
      camera on one Raspberry Pi keep to.  Must fail: the solver not told that
      the shutter rolls
   3  a point followed from each picture to the next wanders off; looked for
      again from where it was first seen it does not.  Must fail: the first
   4  what a followed point and a match are charged (FOLLOW_SIGMA_PX and
      STEREO_FLOOR_PX, off real roads) covers what they do here
   5  a camera knocked half a degree out is picked up where it lies.  Must
      fail: the same without tracks.level

The pictures have noise, lens blur and rolling shutter in them.  They have no
motion blur: walking without stopping wants a bright day.
"""
import sys
from dataclasses import replace

from common import Report, benched, np, parallel, place, rigs, scene, shot, spread, step, tracks
from stereo import bundle, drift
from stereo.field import tasks

check = Report("check_calibration")
CAMERAS = (1, 2, 4)
PAIRS = 5
PACE = 1.2                                             # m/s
TURNING = np.radians([4.0, 12.0, 6.0])                 # rad/s, what a hand-held thing does between steps
SYNC = 50e-6                                           # s
KNOCK = np.radians([0.5, -0.2, 0.3])


def far_error(truth, belief, Z=100.0):
    x = np.array([-0.45, -0.2, 0.0, 0.2, 0.45])
    return rigs.misread(truth, belief, np.stack([x * Z, 0 * x, np.full(5, Z)], 1))[0]


def taken(job):
    """One pair: standing still, or on the move."""
    seed, rig, k, moving = job
    m = step(k)
    if not moving:
        return shot((seed, rig, m, 10 * k, None))
    way = np.array([0.1, 0.0, 1.0]) / np.hypot(0.1, 1.0)
    swing = TURNING * [np.cos(1.9 * k), np.cos(1.3 * k + 0.4), np.cos(2.3 * k)]
    return scene.shoot(place(seed), rig, scene.Motion(m.R, m.C, PACE * way, swing), delay=SYNC, seed=10 * k)


def run(rig, shots, anchored=True, levelled=True):
    """What tasks.recalibrate does, with its parts to hand."""
    prior, dm = drift.prior(rig), tasks.d_max(rig)
    start = tracks.level(rig, *shots[0], prior, dm) if levelled else rig
    tk, maps = tracks.Tracker(start, dm), start.maps()
    if not anchored:
        tk._anchor = lambda L, surface: None
    for p in shots:
        tk.add(*tracks.rectify(start, *p, maps))
    return tk.tracks(), start, prior


def wander(seed, truth, tr):
    """px, how far each sighting is from where the point first seen there
    really is by then: {pairs since: spread of the left}, spread of the
    right against the left in the same pair."""
    left, right = {}, []
    first = np.argmax(np.isfinite(tr.obs[..., 0]), axis=1)
    for k0 in range(PAIRS):
        i = np.where(np.isfinite(tr.obs[:, k0, 0]) & (first == k0))[0]
        m0 = step(k0)
        x, y = truth.left.ray(tr.obs[i, k0, 0], tr.obs[i, k0, 1])
        d = np.stack([x, y, np.ones_like(x)], 1) @ m0.R
        s, _ = place(seed).cast(m0.C, d)
        ok = np.isfinite(s) & (s < 400)
        i, X = i[ok], m0.C + s[ok, None] * d[ok]
        for k in range(k0, PAIRS):
            m = step(k)
            q = (X - m.C) @ m.R.T
            g = (q - truth.b) @ truth.R.T
            l = np.stack(truth.left.pixel(q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]), 1)
            r = np.stack(truth.right.pixel(g[:, 0] / g[:, 2], g[:, 1] / g[:, 2]), 1)
            e = tr.obs[i, k] - np.concatenate([l, r], 1)
            e = e[np.isfinite(e).all(1)]
            left.setdefault(k - k0, []).append(e[:, :2])
            if k == k0:
                right.append(e[:, 2])
    return {n: spread(np.concatenate(v)) for n, v in left.items()}, spread(np.concatenate(right))


def solving(job):
    what, seed, rig, truth, shots = job
    try:
        tr, start, prior = run(rig, shots, what != "not anchored", what != "not levelled")
        sol = bundle.calibrate(tr, replace(start, rolling=what != "not told"), prior)
    except ValueError as e:
        return str(e)
    return far_error(truth, sol.rig), sol.sigma_px(), tasks.trusted(sol), sol.moved, len(sol.used), \
        wander(seed, truth, tr) if what in ("still", "not anchored") else None


def main():
    cams = {s: benched(s) for s in CAMERAS}
    s0 = CAMERAS[0]
    turned = cams[s0][0].c.copy()
    turned[rigs.I_W] += KNOCK
    knocked = cams[s0][0].moved(turned)
    for s in CAMERAS:
        place(s)                                       # made once, here, for every process to inherit
    jobs = [(s, cams[s][0], k, moving) for moving in (False, True) for s in CAMERAS for k in range(PAIRS)]
    jobs += [(s0, knocked, k, False) for k in range(PAIRS)]
    got = parallel(taken, jobs)
    walks = [got[i:i + PAIRS] for i in range(0, len(got), PAIRS)]
    n = len(CAMERAS)
    out = parallel(solving, [("still", s, cams[s][1], cams[s][0], w) for s, w in zip(CAMERAS, walks[:n])] +
                   [("moving", s, cams[s][1], cams[s][0], w) for s, w in zip(CAMERAS, walks[n:2 * n])] +
                   [("not anchored", s0, cams[s0][1], cams[s0][0], walks[0]),
                    ("knocked", s0, cams[s0][1], knocked, walks[-1]), ("not levelled", s0, cams[s0][1], knocked, walks[-1])] +
                   [("not told", s, cams[s][1], cams[s][0], w) for s, w in zip(CAMERAS, walks[n:2 * n])])
    still, moving, (loose, hit, lost), blind = out[:n], out[n:2 * n], out[2 * n:2 * n + 3], out[2 * n + 3:]

    before = [np.abs(far_error(cams[s][0], cams[s][1])).max() for s in CAMERAS]
    for name, rows in (("standing still for five pairs a step apart (1)", still), ("without stopping (2)", moving)):
        failed = [r for r in rows if isinstance(r, str)]
        worst = [np.abs(r[0]).max() for r in rows if not isinstance(r, str)]
        check("%s: under the budget's floor at 100 m, and trusted" % name,
              not failed and max(worst) < bundle.CALIBRATION_FLOOR_PX and all(r[2][0] for r in rows),
              "; ".join(failed) or "%s px before, %s after; stated %s; %s m, %s points" % (
                  np.round(before, 2), np.round(worst, 3), np.round([r[1] for r in rows], 3), np.round([r[3] for r in rows], 1), [r[4] for r in rows]))

    e = [np.inf if isinstance(r, str) else np.abs(r[0]).max() for r in blind]
    check("must fail: not told that the shutter rolls (2)", np.median(e) > 3 * bundle.CALIBRATION_FLOOR_PX, "%s px" % np.round(e, 2))

    kept, gone = still[0][5][0], loose[5][0]
    show = lambda w: ", ".join("%d: %.3f" % q for q in sorted(w.items()))
    check("a point looked for from where it was first seen stays put (3)", kept[4] < 1.5 * kept[1], "px after so many pairs, %s" % show(kept))
    check("must fail: followed from each picture to the next (3)", gone[4] > 2 * kept[4], "%s" % show(gone))
    follow = max(max(v for k, v in r[5][0].items() if k) for r in still)
    stereo = max(r[5][1] for r in still)
    check("what a followed point is charged covers it (4)", follow < tracks.FOLLOW_SIGMA_PX, "%.3f px" % follow)
    check("and what a match is charged (4)", stereo < tracks.STEREO_FLOOR_PX, "%.3f px" % stereo)
    e = np.abs(hit[0]).max() if not isinstance(hit, str) else np.inf
    check("knocked half a degree out, it is picked up (5)", e < bundle.CALIBRATION_FLOOR_PX, "%.1f px before, %s" % (
        np.abs(far_error(knocked, cams[s0][1])).max(), hit if isinstance(hit, str) else "%.3f after" % e))
    check("must fail: without looking for the rows first (5)", isinstance(lost, str) or not lost[2][0] or np.abs(lost[0]).max() > 5 * e,
          lost if isinstance(lost, str) else "%.2f px, %s" % (np.abs(lost[0]).max(), lost[2][1]))
    return check.done()


if __name__ == "__main__":
    sys.exit(main())
