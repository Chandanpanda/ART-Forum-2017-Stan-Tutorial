"""The command line over capture, bench and tasks: see __init__.py."""
import argparse
import os
import sys

import cv2
import numpy as np

from .. import rig as rigs
from . import bench, board, example, pairs, tasks


def write_rig(rig, path):
    rigs.write(rig, path)
    print("written to %s" % path)


def tell(rig):
    """What a calibration means at the ranges people ask about."""
    W, H = rig.size
    for Z in (30.0, 100.0, 300.0):
        px = rig.calibration_sigma_px(W / 2.0, H / 2.0, rig.disparity(Z))
        px = float(np.hypot(px, tasks.CALIBRATION_FLOOR_PX))
        print("  at %3.0f m the calibration is good to %.2f m" % (Z, Z ** 2 / (rig.f * rig.B) * px))


def finish(sol, out):
    ok, why = tasks.trusted(sol)
    for n in sol.notes:
        print("  note: " + n)
    print("%s: %s" % ("GOOD" if ok else "DO NOT USE IT", why))
    if ok:
        tell(sol.rig)
        write_rig(sol.rig, out)
    return 0 if ok else 1


def picture(r, path, across=8, down=6):
    """The left picture with a range written in each part of it: the median
    of what was measured there."""
    im = cv2.cvtColor(r.picture, cv2.COLOR_GRAY2BGR)
    H, W = im.shape[:2]
    size = W / 1640.0
    for i in range(down):
        for j in range(across):
            m = (r.u // (W / across) == j) & (r.v // (H / down) == i) & np.isfinite(r.range_m)
            if m.sum() < 3:
                continue
            k = np.where(m)[0][np.argsort(r.range_m[m])[m.sum() // 2]]
            p = int(r.u[k]), int(r.v[k])
            cv2.circle(im, p, int(5 * size), (0, 200, 255), -1)
            for colour, thick in (((0, 0, 0), 5), ((255, 255, 255), 2)):
                cv2.putText(im, "%.4g m" % r.range_m[k], (p[0] + int(8 * size), p[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * size, colour,
                            max(1, int(thick * size)), cv2.LINE_AA)
    cv2.imwrite(path, im)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m stereo.field", description="The stereo camera in the field.")
    sub = ap.add_subparsers(dest="do", required=True)

    def command(name, what, rig=True):
        p = sub.add_parser(name, help=what, description=what)
        if name == "live":
            p.add_argument("--from", dest="folder", metavar="FOLDER", help="play pairs taken before instead of using the cameras: a rehearsal, "
                                                                          "on any computer")
        else:
            p.add_argument("folder", help="of pairs: 0000_L.png, 0000_R.png, ...")
        p.set_defaults(shrink=1)
        if name not in ("capture", "bench", "sharp"):
            p.add_argument("--shrink", type=int, choices=(1, 2, 3, 4), default=None if name == "live" else 1, help="average so many pixels, each way, into one: 2 for a lens that `sharp` finds "
                                                      "soft.  Four times faster, and nothing lost")
        if rig:
            p.add_argument("--rig", required=name != "live", default="rig.json", help="the calibration, as bench or walk wrote it" + (
                "; where there is none yet the page leads through making one" if name == "live" else ""))
            p.add_argument("--nearest", type=float, default=tasks.NEAREST, help="m, the nearest thing worth matching")
        return p

    p = command("capture", "take pairs with two cameras on a Raspberry Pi", rig=False)
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--every", type=float, help="s between pairs; without it each waits for Enter")
    p.add_argument("--left", type=int, default=0, help="the left camera's number")
    p.add_argument("--right", type=int, default=1)
    p = command("live", "ranges as you look, on a phone's browser")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--left", type=int, help="the left camera's number, if not the one the calibration has")
    p.add_argument("--right", type=int)
    p.add_argument("--out", help="where the calibration goes that walking with it gives; over --rig if not said")
    p = sub.add_parser("example", help="a walk nobody took, to try all this on before there is a camera", description="Draw six pairs of a place that "
                       "is not there, and write them with a calibration from before the camera had moved.")
    p.add_argument("folder")
    p = sub.add_parser("board", help="the chessboard, to print", description="Write the chessboard to calibrate with as a PDF, to be printed at 100%%.")
    p.add_argument("file")
    p.add_argument("--paper", default="A3", help="A2 is better still, if it can be printed")
    p = command("bench", "calibrate from pictures of a printed chessboard", rig=False)
    p.add_argument("--board", default="%dx%d" % board.BOARD, help="its inner corners, across x down")
    p.add_argument("--square", type=float, required=True, help="mm, one square's side, measured on the print")
    p.add_argument("--baseline", type=float, help="mm between the lenses, off a steel rule")
    p.add_argument("--out", default="rig.json")
    p = command("walk", "recalibrate from pairs of one place taken a step apart")
    p.add_argument("--out", default="rig.json")
    p = command("known", "recalibrate from one pair and something whose distance is known")
    p.add_argument("--at", type=float, nargs=2, action="append", required=True, metavar=("U", "V"), help="its pixel in the left picture")
    p.add_argument("--range", type=float, action="append", required=True, help="m to it from the left lens")
    p.add_argument("--sigma", type=float, action="append", help="m, how well that is known (1%% if not given)")
    p.add_argument("--pair", type=int, default=0)
    p.add_argument("--out", default="rig.json")
    p = command("measure", "ranges, with their errors")
    p.add_argument("--at", type=float, nargs=2, action="append", metavar=("U", "V"), help="left pixels; without them, everywhere")
    p.add_argument("--pair", type=int, default=0)
    p.add_argument("--out", default="ranges.jpg")
    p = command("sharp", "how small a pixel this lens really fills")
    p.add_argument("--pair", type=int, default=0)
    p = command("drift", "what warming up moves, from pairs of a still scene", rig=False)
    p.add_argument("--csv", help="write every line here as well")
    a = ap.parse_args(argv)

    if a.do == "board":
        page = board.pdf(a.paper)
        with open(a.file, "wb") as f:
            f.write(page)
        print("written to %s: squares of %d mm on %s.  Print it at 100%%, and measure what comes out" % (a.file, board.drawing(a.paper)[1], a.paper.upper()))
        return 0
    if a.do == "example":
        wall = example.write(a.folder)
        print("written to %s.  The wall in the middle is %.0f m away in the first and %.0f in the last.  To look at it:\n"
              "  python3 -m stereo.field live --from %s --rig %s" % (a.folder, wall[0], wall[-1], a.folder, os.path.join(a.folder, "rig.json")))
        return 0
    if a.do == "capture":
        from . import capture
        capture.take(a.folder, a.count, a.every, a.left, a.right)
        return 0
    if a.do == "live":
        from . import live
        if (a.left is None) != (a.right is None):
            ap.error("give both --left and --right, or neither")
        live.serve(a.rig, a.folder, a.out, a.nearest, a.shrink, a.port, a.left is not None and (a.left, a.right))
        return 0
    ps = pairs.load(a.folder, a.shrink)
    if a.do == "bench":
        rig = bench.calibrate(ps, tuple(int(q) for q in a.board.lower().split("x")), a.square / 1e3, a.baseline and a.baseline / 1e3,
                              os.path.basename(os.path.abspath(a.folder)), print)
        print("GOOD: now walk with it, outside")
        tell(rig)
        write_rig(rig, a.out)
        return 0
    if a.do == "drift":
        log = tasks.drift_log(ps, say=print)
        if a.csv:
            with open(a.csv, "w") as f:
                f.write("t_s,temp_C,left_u,left_v,right_u,right_v,apart_u,apart_v\n")
                for m in log:
                    f.write(",".join("%.4f" % v for v in (m.t, m.temp) + m.left + m.right + m.apart) + "\n")
        per = tasks.per_kelvin(log)
        print("the temperature did not move enough to say how much per degree" if per is None else
              "per degree: " + ", ".join("%s %+.3f px" % q for q in per.items()))
        return 0
    rig = rigs.read(a.rig)
    if a.do == "walk":
        return finish(tasks.recalibrate(rig, ps, a.nearest, say=print), a.out)
    pair = ps[a.pair]
    if a.do == "known":
        if len(a.at) != len(a.range):
            ap.error("give one --range for each --at")
        sig = a.sigma or [0.01 * r for r in a.range]
        at = [(u / a.shrink, v / a.shrink, r, s) for (u, v), r, s in zip(a.at, a.range, sig)]
        return finish(tasks.from_known(rig, pair, at, a.nearest), a.out)
    if a.do == "sharp":
        for w, (px, urad) in tasks.sharpness(rig, pair, a.nearest).items():
            print("  shrunk to %4d across: matches scatter by %.2f px, %.0f microradians" % (w, px, urad))
        return 0
    r = tasks.measure(rig, pair, a.at and [(u / a.shrink, v / a.shrink) for u, v in a.at], a.nearest)
    if a.at:
        for (u, v), z, s in zip(a.at, r.range_m, r.sigma_m):
            print("  %6.0f %6.0f   %s" % (u, v, "nothing to match on" if not np.isfinite(z) else "%.2f m, give or take %.2f" % (z, s)))
    else:
        picture(r, a.out)
        print("%d ranges from %.1f to %.0f m; written on %s" % (len(r.u), np.nanmin(r.range_m), np.nanpercentile(r.range_m, 98), a.out))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError) as e:      # said in words by whoever raised it
        sys.exit("cannot do that: %s" % e)
