"""Two cameras somebody already has, tried the way README.md says: pictures of
the chessboard and of a walk as any program would save them, in colour and with
nothing beside them, and then the commands on a computer.

    python3 sim/scripts/stereo/any_pair.py [CM_APART ...]          # a minute and a half for each; 6, 15 and 25 if none is given

They are two Camera Module 3 read out in twos, focused far away, which blurs the
board, and moved since they saw it as far as drift.py has things move.  They are
set down for each picture of the walk, a step nearer and turned some other way.
"""
import os
import shutil
import subprocess
import sys
import tempfile

from common import BOARD, SQUARE, cv2, drift, np, parallel, place, rigs, scene, sheet
from batline.rig.lens import Lens, rodrigues
from stereo.field import pairs, tasks

W, H = 2304, 1296
F = 4.74 / (2 * 1.4e-3)              # px: Raspberry Pi's 4.74 mm lens over 1.4 um pixels
BLURRED, HERE = scene.Sensor(blur_px=2.0), scene.Motion()
VIEWS, STEPS = 20, 6
BOW = 2e-3                           # m: how far the board is from flat


def lens(rng):
    fx = F * (1 + rng.normal(0, 0.01))
    return Lens(W, H, fx, fx, W / 2 + rng.normal(0, 15), H / 2 + rng.normal(0, 15), 0.02 + rng.normal(0, 0.01), -0.05 + rng.normal(0, 0.02), 0.02,
                rng.normal(0, 4e-4), rng.normal(0, 4e-4))


def pair(apart, seed):
    """(as it stands outside, as it was at the board)."""
    rng = np.random.default_rng(seed)
    built = rigs.StereoRig(lens(rng), lens(rng), rodrigues(rng.normal(0, 0.015, 3)), np.array([apart, *rng.normal(0, 0.001, 2)]))
    return drift.drifted(built, drift.Drift(), rng), built


def picture(job):
    what, rig, seed, k = job
    rng = np.random.default_rng([seed, k])
    if what == "walk":
        turn, at = np.radians(rng.normal(0, 2, 3)), [rng.normal(0, 0.1), rng.normal(0, 0.03), 0.9 * k]
        return scene.shoot(place(seed), rig, scene.Motion(rodrigues(turn), np.array(at)) if k else HERE, seed=k)
    z = BOARD[0] * SQUARE * F / (W * rng.uniform(0.35, 0.75))                       # a third to three quarters of the picture across
    way, lean = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(10, 45))
    middle = np.array([rng.uniform(-0.4, 0.4) * z + rig.B / 2, rng.uniform(-0.22, 0.22) * z, z])
    turn = rodrigues([lean * np.cos(way), lean * np.sin(way), 0]) @ rodrigues([0, 0, rng.normal(0, 0.1)])
    return scene.shoot(scene.Scene(sheet(middle, turn, BOW), sky=0.35), rig, sensor=BLURRED, seed=k)


def run(*args):
    p = subprocess.run([sys.executable, "-m", "stereo.field", *args], cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."),
                       capture_output=True, text=True)
    if p.returncode:
        raise SystemExit("%s: %s" % (args[0], (p.stdout + p.stderr).strip()))


def tried(apart, seed, folder):
    truth, built = pair(apart, seed)
    at = lambda n: os.path.join(folder, n)
    shots = parallel(picture, [("board", built, seed, k) for k in range(VIEWS)] + [("walk", truth, seed, k) for k in range(STEPS)])
    for name, some in (("board", shots[:VIEWS]), ("walk", shots[VIEWS:])):
        os.makedirs(at(name))
        for k, two in enumerate(some):
            for im, side in zip(two, "LR"):
                cv2.imwrite(at("%s/%04d_%s.png" % (name, k, side)), cv2.cvtColor(im, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    run("bench", at("board"), "--square", "%g" % (1e3 * SQUARE), "--baseline", "%g" % (1e3 * apart), "--out", at("rig.json"))
    before = rigs.read(at("rig.json"))
    run("walk", at("walk"), "--rig", at("rig.json"), "--out", at("rig.json"))
    after = rigs.read(at("rig.json"))
    out = [np.abs(rigs.misread(truth, r, np.array([[x * 100, 0, 100] for x in (-0.45, 0, 0.45)]))[0]).max() for r in (before, after)]
    r = tasks.measure(after, pairs.load(at("walk"))[0])
    x, y = after.norm(r.u, r.v)
    is_at = scene.true_range(place(seed), truth, after, r.u, r.v, HERE) * np.sqrt(x ** 2 + y ** 2 + 1)            # along the line of sight
    ok = np.isfinite(is_at) & np.isfinite(r.range_m)
    off, far = np.abs(r.range_m - is_at), ok & (is_at > 70) & (is_at < 130)
    print("%3.0f cm apart: at 100 m %.2f px out before the walk and %.3f after.  %d ranges, %.0f%% within the error stated.  Of those at 70 to 130 m half "
          "are within %.1f m, and %.0f is stated" % (100 * apart, *out, ok.sum(), 100 * np.mean((off < r.sigma_m)[ok]), np.median(off[far]),
                                                    np.median(r.sigma_m[far])), flush=True)


def main():
    keep = "--keep" in sys.argv
    for k, cm in enumerate([float(a) for a in sys.argv[1:] if a[0] != "-"] or (6.0, 15.0, 25.0)):
        folder = tempfile.mkdtemp(prefix="any_pair_")
        try:
            tried(cm / 100, 3 + 2 * k, folder)
        finally:
            print("kept in %s" % folder) if keep else shutil.rmtree(folder)


if __name__ == "__main__":
    main()
