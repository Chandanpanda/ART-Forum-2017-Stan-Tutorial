"""Choose the camera: every bar the rods on sale make, at every length the
cables allow, for each pair of eyes.

    python3 sim/scripts/stereo/sweep_camera.py              # the tables, half a minute
    python3 sim/scripts/stereo/sweep_camera.py --range 50   # chosen for another range
    python3 sim/scripts/stereo/sweep_camera.py --drone      # for a drone's loads instead of a hand's

Prices, weights and optics are in stereo/parts.py, the error model in
stereo/budget.py, the rule for choosing in stereo/design.py.  What it chose is
recorded in stereo/chosen.py.
"""
import argparse
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # small matrices: threads only get in each other's way
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spine.duty import QUADROTOR
from stereo import budget, design, parts

RANGES = (10.0, 30.0, 50.0, 100.0, 200.0)


def describe(d, duty, computer="2 GB"):
    say = lambda what, lines, unit: print("  %-14s %s = %.0f %s" % (what, " + ".join("%s %.0f" % (k, v) for k, v in lines.items()),
                                                                     sum(lines.values()), unit))
    print("\n%s" % d.label)
    print("  baseline %.3f m, %.0f degree view, bar turns the eyes by %s" % (
        d.baseline, d.camera.hfov, ", ".join("%.0f urad (%s)" % (v * 1e6, k) for k, v in d.yaw(duty).items())))
    print("  a push of %s kg on one camera buckles a rod" % ", ".join("%.1f (%s)" % (v, k) for k, v in d.push_kg.items()))
    say("weight, g", d.mass(), "g, and about %.0f with a Pi 5" % sum(d.mass(True).values()))
    say("parts, INR", d.cost(), "for one, %.0f each for ten" % sum(d.cost(10).values()))
    print("  %-26s" % "1 sigma of one reading at" + "".join("%9.0f m" % Z for Z in RANGES))
    for name, sharp in (("lens soft to half size", False), ("lens sharp to the pixel", True)):
        b = d.reading(duty, sharp)
        print("  %-26s" % name + "".join("%9.2f m" % b.error(Z) for Z in RANGES)
              + "    1%% to %.0f m, 2%% to %.0f m" % (b.reach(0.01), b.reach(0.02)))
    b = d.reading(duty)
    print("  of which, at 100 m: " + ", ".join("%s %.2f" % (k, v) for k, v in sorted(b.terms(100.0).items(), key=lambda q: -q[1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--range", type=float, default=100.0, help="m, the range it is chosen for")
    ap.add_argument("--drone", action="store_true")
    a = ap.parse_args()
    duty = QUADROTOR if a.drone else budget.HAND
    best = []
    for camera in parts.CAMERAS:
        top = design.longest(camera)
        for length in (top, 700.0, 500.0, 300.0):
            g = design.grid(camera, length)
            d = design.choose(g, a.range, duty)
            if d is None:
                print("%s at %.0f mm: nothing buildable is strong enough" % (camera.name, length))
                continue
            best.append(d)
            print("%-52s %5.0f g %6.0f INR  %5.2f m at %.0f m (sharp %.2f)  push %.1f kg" % (
                d.label, sum(d.mass().values()), sum(d.cost().values()), d.error(a.range, duty), a.range,
                d.error(a.range, duty, True), min(d.push_kg.values())), flush=True)
    for camera in parts.CAMERAS:
        describe(design.choose([d for d in best if d.camera is camera], a.range, duty), duty)


if __name__ == "__main__":
    main()
