"""EVERY STEREO CHECK, IN ONE COMMAND.  Run before and after any change to
sim/stereo, and after one to what it stands on (sim/spine, truss/mount.py,
batline/rig/lens.py).

    python3 sim/scripts/stereo/check_all.py          # about ten minutes on four cores
    python3 sim/scripts/stereo/check_all.py -v       # and every line of each

Cheapest first.  road_evidence.py, which tries the same code on real cameras
against a lidar, is not here: it fetches a gigabyte and runs for an hour.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SUITES = [
    ("check_rig", "the two cameras' geometry, forwards and back"),
    ("check_design", "the error budget, the bar, the parts list and the shop's own offers"),
    ("check_firstbar", "the bar one person glues at a table: that it goes together, holds still and holds"),
    ("check_tubebar", "the same of the bar with two tubes in printed blocks"),
    ("check_scene", "the renderer the picture suites are judged by"),
    ("check_match", "one match: its bias, its scatter and the ones that are wrong"),
    ("check_bundle", "the solver, on points whose every pixel is known"),
    ("check_field", "what is run in the field, on a folder of rendered pictures"),
    ("check_bench", "the chessboard, the two lenses out of its corners, and the guide that asks for it"),
    ("check_live", "ranges as you point it: the quick matcher, the page and its server, and a program that asks"),
    ("check_calibration", "calibrating by walking, on rendered pictures"),
]


def main():
    verbose = "-v" in sys.argv
    print("stereo checks\n")
    t0 = time.time()
    bad = []
    for name, _why in SUITES:
        t1 = time.time()
        p = subprocess.run([sys.executable, os.path.join(HERE, name + ".py")] + (["-v"] if verbose else []), capture_output=True, text=True)
        tail = [l for l in (p.stdout or "").strip().splitlines() if l.strip()]
        last = tail[-1] if tail else ((p.stderr or "").strip().splitlines() or ["?"])[-1]
        ok = p.returncode == 0 and "FAIL" not in (p.stdout or "")
        print("  %s %-18s %5.0fs  %s" % ("ok  " if ok else "FAIL", name, time.time() - t1, last), flush=True)
        if not ok or verbose:
            for line in (p.stdout or "").splitlines():
                if "FAIL" in line or verbose:
                    print("        " + line)
            if p.stderr.strip():
                print("        stderr: " + p.stderr.strip().splitlines()[-1])
        if not ok:
            bad.append(name)
    print("\n%d suites in %.0f s -- %s" % (len(SUITES), time.time() - t0, "all pass" if not bad else "FAILED: " + ", ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
