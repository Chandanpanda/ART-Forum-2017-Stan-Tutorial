"""The stereo rig's geometry: raw pixels, rectified ones, and ranges.

    python3 sim/scripts/stereo/check_rig.py [-v]

   1  raw to rectified and back is where it started
   2  points put through a drifted camera's own lenses come out on the same
      row in both rectified pictures, at the disparity their range asks for.
      Must fail: read with the bench calibration, as if nothing had moved
   3  a small yaw costs Z^2 yaw / B, the sentence the whole budget is built on
   4  the gradient the error bars use is what moving each number really does
   5  a rig scaled to a half-size picture reads the same ranges
   6  written to JSON and read back it is the same rig
   7  no movement changes the length of the baseline
   8  the maps handed to OpenCV point at the pixels to_raw names, in OpenCV's
      convention
"""
import json
import sys
from dataclasses import replace

from common import BASELINE, F, H, Report, W, camera, np
from stereo import rig as rigs

check = Report("check_rig")


def main():
    rng = np.random.default_rng(0)
    truth, bench = camera(1)
    n = 400
    u, v, d = rng.uniform(30, W - 30, n), rng.uniform(30, H - 30, n), rng.uniform(4, 200, n)

    raw = truth.to_raw(*truth.norm(u, v), *truth.norm(u - d, v))
    back = truth.from_raw(*raw)
    err = max(np.abs(np.subtract(a, b)).max() for a, b in zip(back, truth.norm(u, v) + truth.norm(u - d, v))) * F
    check("raw to rectified and back, to a millionth of a pixel (1)", err < 1e-6, "%.1e px" % err)

    Z = np.exp(rng.uniform(np.log(4), np.log(500), n))
    P = np.stack([rng.uniform(-0.5, 0.5, n) * Z, rng.uniform(-0.4, 0.4, n) * Z, Z], 1)
    dx, dy = rigs.misread(truth, truth, P)
    check("a drifted camera read as it stands has no error (2)", max(np.abs(dx).max(), np.abs(dy).max()) < 1e-6, "%.1e px" % np.abs(dx).max())
    dx, dy = rigs.misread(truth, bench, P)
    check("must fail: read as the bench left it (2)", np.median(np.abs(dx)) > 0.3, "typically %.2f px sideways, %.2f up and down" % (
        np.median(np.abs(dx)), np.median(np.abs(dy))))

    # read with a rig believed to be turned by `yaw`, at the picture's centre
    plain = rigs.ideal(truth.bench_left, BASELINE)
    plain = replace(plain, bench_left=replace(plain.bench_left, cx=W / 2, cy=H / 2, k1=0.0, k2=0.0, k3=0.0, p1=0.0, p2=0.0, fx=F, fy=F))
    plain = replace(plain, bench_right=plain.bench_left)
    yaw, far = 50e-6, np.array([[BASELINE / 2, 0.0, 100.0]])
    c = np.zeros(rigs.NC)
    c[1] = yaw
    off = rigs.misread(plain, plain.moved(c), far)[0][0]
    dZ = plain.range(plain.disparity(100.0) + off) - 100.0
    want = 100.0 ** 2 * yaw / BASELINE
    check("50 microradians of yaw is Z^2 yaw / B metres at 100 m (3)", abs(abs(dZ) / want - 1) < 0.01, "%.3f m, %.3f wanted" % (abs(dZ), want))

    # the gradient against moving the belief and reading the same pictures again
    q = P[:60]
    xl, yl, xr, yr = truth.from_raw(*truth.left.pixel(q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]),
                                    *truth.right.pixel(*((q - truth.b) @ truth.R.T)[:, :2].T / ((q - truth.b) @ truth.R.T)[:, 2]))
    uu, vv = truth.pix(xl, yl)
    G = truth.disparity_gradient(uu, vv, (xl - xr) * truth.f)
    worst = 0.0
    for j, size in enumerate([1e-4] * 3 + [1e-4] * 2 + [0.05, 0.05, 1e-4, 1e-3, 1e-3, 1e-3, 1e-4, 1e-4] * 2):
        e = np.zeros(rigs.NC)
        e[j] = size
        # misread() also turns its reference range with the belief's axes; the raw reading alone is wanted
        read = lambda r: (lambda a: (a[0] - a[2]) * r.f)(r.from_raw(*truth.to_raw(xl, yl, xr, yr)))
        change = (read(truth.moved(truth.c + e)) - read(truth.moved(truth.c - e))) / 2
        worst = max(worst, np.abs(change - G[:, j] * size).max() / max(np.abs(change).max(), 1e-9))
    check("the gradient behind the error bars, all 21 numbers (4)", worst < 1e-3, "worst %.1e of its own size" % worst)

    half = truth.scaled(0.5)
    raw = np.array(truth.to_raw(*truth.norm(u, v), *truth.norm(u - d, v)))
    a, b = truth.from_raw(*raw), half.from_raw(*(raw / 2))
    zs = truth.range((a[0] - a[2]) * truth.f), half.range((b[0] - b[2]) * half.f)
    check("a half-size picture reads the same ranges (5)", np.abs(zs[0] / zs[1] - 1).max() < 1e-9 and half.size == (W // 2, H // 2),
          "%.1e" % np.abs(zs[0] / zs[1] - 1).max())

    kept = replace(truth, rolling=True, bench_sigma=rng.random(rigs.NC), cov=np.diag(rng.random(rigs.NC)))
    again = rigs.StereoRig.from_dict(json.loads(json.dumps(kept.to_dict())))
    check("through JSON and back (6)", np.abs(np.subtract(again.from_raw(*raw), a)).max() < 1e-12 and again.rolling and
          np.array_equal(again.cov, kept.cov) and np.array_equal(again.bench_sigma, kept.bench_sigma))

    lengths = [np.linalg.norm(camera(s)[0].b) - np.linalg.norm(camera(s)[1].b) for s in range(20)]
    check("no movement changes the baseline's length (7)", np.abs(lengths).max() < 1e-12)

    (mu, mv), _ = truth.maps()
    i, j = 300, 1100
    want = truth.to_raw(*truth.norm(j + 0.5, i + 0.5), *truth.norm(j + 0.5, i + 0.5))
    check("the maps are half a pixel off ours, as OpenCV counts (8)", abs(mu[i, j] - (want[0] - 0.5)) < 1e-3 and abs(mv[i, j] - (want[1] - 0.5)) < 1e-3)
    return check.done()


if __name__ == "__main__":
    sys.exit(main())
