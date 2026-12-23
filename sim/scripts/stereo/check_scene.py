"""The renderer the matcher and the calibration are judged on, held to a
hundredth of a pixel, because they are judged in hundredths.

    python3 sim/scripts/stereo/check_scene.py [-v]

   1  the lens inverted on a small grid is the lens inverted everywhere
   2  a textured board lands where the lens model says: matched between the
      two pictures, with neither noise nor blur, it reads its own range at
      every distance and slant.  Must fail: a texture whose tile is not
      2^k + 1, whose mip levels slide against one another
   3  true_range is the board's range
   4  the noise is the sensor's: photons, read-out, the square-root encoding
   5  a rolling shutter in a turn slants the picture by the turn times the
      time between rows
"""
import sys

from common import F, H, Report, W, camera, np, parallel, scene, spread, tracks
from stereo import match

check = Report("check_scene")
EX, EY = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])


def wall(Z, yaw=0.0, tile=1025, seed=5):
    """One textured board, a texel to a third of a pixel."""
    right = np.array([np.cos(yaw), 0.0, np.sin(yaw)])
    tex = scene.Texture(scene.dead_leaves(tile, seed=seed))
    return scene.Scene([scene.Board(np.array([0.3, 0.0, Z]), right, EY, 1.5 * Z, 1.0 * Z, tex, 3 * F / Z)])


def reading(job):
    """(bias, spread) px of a wall's disparity, read by the right rig."""
    Z, yaw, seed = job
    truth, _ = camera(seed)
    s = wall(Z, yaw)
    d0 = int(round(truth.disparity(Z)))
    L, R = scene.shoot(s, truth, sensor=scene.Sensor(noise=False, blur_px=0.6), ss=3)
    l, r = tracks.rectify(truth, L, R)
    c = match.corners(l, 1500)
    c = c[(np.abs(c[:, 0] - W / 2) < 400) & (np.abs(c[:, 1] - H / 2) < 250) & (c[:, 0] > d0 + 30)]
    m = match.match(l, r, c[:, 0], c[:, 1], max(64.0, 1.6 * d0))
    Zt = scene.true_range(s, truth, truth, m.u, m.v)
    ok = m.good() & np.isfinite(Zt)
    e = (m.d - truth.disparity(Zt))[ok]
    return float(np.median(e)), spread(e), int(ok.sum()), float(np.median(Zt[ok]))


def main():
    truth, _ = camera(3)
    lens = truth.left
    (nu, A), (nv, B) = scene._chebyshev(0, W, np.arange(W) + 0.25), scene._chebyshev(0, H, np.arange(H) + 0.75)
    x, y = lens.ray(*np.meshgrid(nu, nv))
    uu, vv = np.meshgrid(np.arange(0, W, 37) + 0.25, np.arange(0, H, 29) + 0.75)
    xe, ye = lens.ray(uu, vv)
    err = max(np.abs((B @ x @ A.T)[::29, ::37] - xe).max(), np.abs((B @ y @ A.T)[::29, ::37] - ye).max()) * F
    check("the lens inverted on 32 x 32 points is the lens (1)", err < 1e-9, "%.1e px" % err)

    jobs = [(8.0, 0.0, 1), (30.0, 0.5, 2), (100.0, -0.5, 3), (250.0, 0.3, 4)]
    got = parallel(reading, jobs)
    check("a wall reads its own range at 8 to 250 m, level and slanting, to 0.01 px (2)", max(abs(g[0]) for g in got) < 0.01,
          "; ".join("%.0f m: %+.4f px, spread %.3f, %d points" % ((j[0],) + g[:3]) for j, g in zip(jobs, got)))
    try:
        wall(30.0, tile=1024)
        refused = False
    except ValueError:
        refused = True
    check("must fail: a tile of 1024 (2)", refused)
    check("true_range is the wall's range (3)", all(abs(g[3] / j[0] - 1) < 0.12 for g, j in zip(got, jobs)) and abs(got[0][3] / 8.0 - 1) < 0.02,
          str([round(g[3], 1) for g in got]))

    grey = scene.Scene([scene.Board(np.array([0, 0, 10.0]), EX, EY, 40.0, 30.0, scene.Texture(np.full((257, 257), 0.6, np.float32)), 10.0)])
    q = scene.Sensor()
    im = grey.render(lens, np.eye(3), np.zeros(3), q, seed=1, roi=(400, 300, 600, 400)).astype(float)
    e = 0.6 * q.exposure * q.full_well
    want = 255.0 / 2 / np.sqrt(e * q.full_well) * np.sqrt(e + q.read_noise ** 2)
    want = np.hypot(want, 1 / np.sqrt(12))                 # and the rounding to 8 bits
    check("the noise is the photons' and the read-out's (4)", abs(im.std() / want - 1) < 0.03, "%.3f, %.3f wanted" % (im.std(), want))
    check("and the level is the encoding's (4)", abs(im.mean() - 255 * np.sqrt(e / q.full_well)) < 0.1, "%.2f" % im.mean())

    # turning at 0.5 rad/s: rows far from the middle look from another heading
    s, w = wall(60.0), np.array([0.0, 0.5, 0.0])
    quiet = scene.Sensor(noise=False)
    still, turning = (s.render(lens, np.eye(3), np.zeros(3), quiet, m) for m in (None, scene.Motion(w=w)))
    p = match.corners(still, 3000) - 0.5
    p = np.round(p[np.abs(p[:, 0] - W / 2) < 300])
    q_, ncc, _, _ = match.align(still, turning, p, p)
    row = (p[:, 1] + 0.5 - H / 2)
    ok = (ncc > 0.97)
    slope = np.polyfit(row[ok], (q_ - p)[ok, 0], 1)[0]
    want = -0.5 * F * quiet.line_time
    check("a turn slants the picture as its rows are read (5)", abs(slope / want - 1) < 0.1, "%.5f px a row, %.5f wanted" % (slope, want))
    return check.done()


if __name__ == "__main__":
    sys.exit(main())
