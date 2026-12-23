"""Does calibrating by moving work on real cameras, judged by a lidar?

    python3 sim/scripts/stereo/road_evidence.py --cache DIR [--drives 8] [--path 20] [--look DIR]

Rendered pictures (check_calibration) can only say that the code agrees with
the renderer.  This runs the same code on Argoverse 2's stereo cameras: a
50 cm pair on the roof of a car, with a lidar beside it (Wilson et al.
2021).  Every drive that stands still for a second and drives somewhere
before or after it is used:

    1  the pairs taken over --path metres of driving go through
       tracks.Tracker and bundle.calibrate, exactly as the product's would.
       No lidar, no GPS, no wheel speed
    2  at the standstill the lidar and the cameras see the same still scene.
       Every lidar point on a smooth surface is matched in the pictures, and
       the SAME matches are read twice: with the calibration the dataset
       supplies, and with the one found in step 1
    3  what is reported is disparity error in pixels, because that carries
       over to another camera and another baseline; metres do not

The drives the solver itself says not to trust (`refused`) are counted and
left out of the summary, as the product would leave them out.

Each drive is about 25 MB to fetch and half a minute to run, so this is not
in check_all.  Needs pyarrow, which nothing else here does.

THE FOOTAGE IS LICENSED FOR NON-COMMERCIAL USE (CC BY-NC-SA 4.0).  It is
evidence for deciding what to build.  Neither it nor pictures made from it
belong in a product, an advertisement or this repository.
"""
import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import cv2
import numpy as np

from batline.rig.lens import Lens
from stereo import bundle, drift, match, rig as rigs, tracks

BASE = "https://argoverse.s3.amazonaws.com/"
SPLIT = "datasets/av2/sensor/val/"
LEFT, RIGHT = "stereo_front_left", "stereo_front_right"
CACHE = None
# How wrong this dataset's own calibration may be: sized on what the first
# runs found of it (a pitch of up to a milliradian, a baseline out by
# millimetres, a tenth of a pixel of high-order distortion left in the
# pictures).  Looser than drift.Drift, which is about our own camera.
SUPPLIED = drift.Drift(mount=5e-3, baseline=8e-3, centre_px=4.0, full_width=2048, focal=2e-3, k1=1e-2, k2=4e-2, k3=4e-2,
                       decentre=1e-3)
D_MAX = 192               # px: 4.4 m, nearer than the bonnet
BONNET = 1150             # the first row of the car itself


# =============================================================== THE DATASET
def fetch(key):
    p = os.path.join(CACHE, key.split("sensor/")[1])
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        for k in range(4):
            try:
                d = urllib.request.urlopen(BASE + urllib.parse.quote(key), timeout=60).read()
                break
            except OSError:
                if k == 3:
                    raise
                time.sleep(2 ** k)
        with open(p + ".part", "wb") as f:
            f.write(d)
        os.replace(p + ".part", p)
    return p


def listing(prefix, folders=False):
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if folders:
            q["delimiter"] = "/"
        if token:
            q["continuation-token"] = token
        x = urllib.request.urlopen(BASE + "?" + urllib.parse.urlencode(q), timeout=60).read().decode()
        out += re.findall(r"<CommonPrefixes><Prefix>(.*?)</Prefix>" if folders else r"<Key>(.*?)</Key>", x)
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", x)
        if not m:
            return out
        token = m.group(1)


def table(key):
    import pyarrow.feather as feather
    t = feather.read_table(fetch(key))
    return {k: t[k].to_numpy(zero_copy_only=False) for k in t.column_names}


def stamp(key):
    return int(key.rsplit("/", 1)[1].split(".")[0]) / 1e9


def quat(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def supplied_rig(log):
    """The dataset's calibration as a StereoRig, and the left camera's pose in
    the vehicle.  Its pictures are ALREADY UNDISTORTED, though the files give
    k1..k3: applying them again bent the field by pixels, which is how it was
    found out -- the solver asked for the opposite distortion on every drive."""
    i, e = table(SPLIT + log + "/calibration/intrinsics.feather"), table(SPLIT + log + "/calibration/egovehicle_SE3_sensor.feather")
    lens, pose = {}, {}
    for n in (LEFT, RIGHT):
        k = np.where(i["sensor_name"] == n)[0]
        if not len(k):
            return None
        k = k[0]
        lens[n] = Lens(int(i["width_px"][k]), int(i["height_px"][k]), *[float(i[q][k]) for q in ("fx_px", "fy_px", "cx_px", "cy_px")])
        k = np.where(e["sensor_name"] == n)[0]
        if not len(k):
            return None
        k = k[0]
        pose[n] = quat(*[float(e[q][k]) for q in ("qw", "qx", "qy", "qz")]), np.array([float(e[q][k]) for q in ("tx_m", "ty_m", "tz_m")])
    (Rl, tl), (Rr, tr) = pose[LEFT], pose[RIGHT]
    return rigs.StereoRig(lens[LEFT], lens[RIGHT], Rr.T @ Rl, Rl.T @ (tr - tl), name=log), Rl, tl


def journey(log):
    """(times, distance along the road, still?) at 10 Hz, from the car's own
    pose.  Only used to choose pictures and to say how far it went."""
    p = table(SPLIT + log + "/city_SE3_egovehicle.feather")
    t = p["timestamp_ns"] / 1e9
    o = np.argsort(t)
    g = np.arange(t[o][0], t[o][-1], 0.1)
    X = np.stack([np.interp(g, t[o], p[k][o]) for k in ("tx_m", "ty_m", "tz_m")], 1)
    step = np.linalg.norm(np.diff(X, axis=0), axis=1)
    return g, np.concatenate([[0], np.cumsum(step)]), np.append(step < 0.003, False)


def plan(log, path):
    """What to use of a drive: ([left picture keys while moving], [(left
    picture, lidar sweep) while still]), or a reason why not."""
    g, s, still = journey(log)
    if still.sum() < 10:
        return "never stands still"
    if supplied_rig(log) is None:
        return "no stereo calibration"
    left = sorted(listing(SPLIT + log + "/sensors/cameras/" + LEFT + "/"), key=stamp)
    sweeps = listing(SPLIT + log + "/sensors/lidar/")
    tl, td = np.array([stamp(k) for k in left]), np.array([stamp(k) for k in sweeps])
    at = np.interp(tl, g, s)
    quiet = g[still]
    before, after = np.where(tl <= quiet[0])[0][::-1], np.where(tl >= quiet[-1])[0]
    best = []
    for side in (before, after):                 # outwards from the standstill
        pick = []
        for i in side:
            if pick and abs(at[i] - at[pick[-1]]) > 3.5:
                break                            # too fast for 5 pairs a second: nothing carries over
            if not pick or abs(at[i] - at[pick[-1]]) >= 0.25:
                pick.append(i)
            if abs(at[pick[-1]] - at[pick[0]]) >= path:
                break
        if len(pick) > 1 and (not best or abs(at[pick[-1]] - at[pick[0]]) > abs(at[best[-1]] - at[best[0]])):
            best = pick
    if len(best) < 2 or abs(at[best[-1]] - at[best[0]]) < min(1.0, path / 2):
        return "stands still throughout"
    if len(best) > 14:                           # evenly in distance
        want = np.linspace(at[best[0]], at[best[-1]], 14)
        best = [best[k] for k in sorted({int(np.argmin(np.abs(at[best] - w))) for w in want})]
    stops = []
    for q in (0.1, 0.5, 0.9):
        j = int(np.argmin(np.abs(td - quiet[int(q * (len(quiet) - 1))])))
        pair = (left[int(np.argmin(np.abs(tl - td[j])))], sweeps[j])
        if pair not in stops:
            stops.append(pair)
    return [left[i] for i in sorted(best)], stops


def pictures(key):
    return tuple(cv2.imread(fetch(k), 0) for k in (key, key.replace(LEFT, RIGHT)))


# ================================================================ THE JUDGE
def smooth(u, v, d, du=12.0, dv=22.0, tol=0.25, least=4):
    """Lidar points whose neighbours in the picture are on the same smooth
    surface: at least `least` within (du, dv) px, every one within `tol` px
    of disparity.  An edge is where a lidar and a camera see different
    things, and is nobody's error."""
    o = np.argsort(u)
    ok = np.zeros(len(u), bool)
    us = u[o]
    lo, hi = np.searchsorted(us, us - du), np.searchsorted(us, us + du, side="right")
    for a, (l, h) in enumerate(zip(lo, hi)):
        k = o[l:h]
        near = ((u[k] - us[a]) / du) ** 2 + ((v[k] - v[o[a]]) / dv) ** 2 < 1.0
        ok[o[a]] = near.sum() > least and np.abs(d[k][near] - d[o[a]]).max() < tol
    return ok


def judge(rig, bench, stops, Rl, tl):
    """(range by lidar, disparity error with `bench`, with `rig`) at every
    smooth lidar point of the standstill, the same matches read both ways."""
    out = []
    maps = rig.maps()
    for key, sweep in stops:
        L, R = tracks.rectify(rig, *pictures(key), maps)
        s = table(sweep)
        X = (np.stack([s["x"], s["y"], s["z"]], 1).astype(float) - tl) @ Rl          # left camera's frame, m
        q = X @ rig.rectification().T
        q, X = q[q[:, 2] > 20], X[q[:, 2] > 20]
        u, v = rig.pix(q[:, 0] / q[:, 2], q[:, 1] / q[:, 2])
        W, H = rig.size
        m = (u > 20) & (u < W - 20) & (v > 20) & (v < H - 20)
        u, v, q, X = u[m], v[m], q[m], X[m]
        m = smooth(u, v, rig.disparity(q[:, 2]))
        u, v, q, X = u[m], v[m], q[m], X[m]
        g = match.match(L, R, u, v, D_MAX)
        m = g.good(offset=1.0) & (np.abs(g.d - rig.disparity(q[:, 2])) < 4)
        g, X = g.take(m), X[m]
        raw = rig.to_raw(*rig.norm(g.u, g.v), *rig.norm(g.u - g.d, g.v + g.e))
        e = []
        for r in (bench, rig):
            xl, _, xr, _ = r.from_raw(*raw)
            e.append((xl - xr) * r.f - r.disparity(X @ r.rectification()[2]))
        out.append(np.stack([X[:, 2]] + e, 1))
    return np.concatenate(out)


def noise(sol, tr):
    """px, (left, right): 1 sigma of a sighting sideways, read off the 95% point
    of the residuals so that their tails count (tracks.FOLLOW_SIGMA_PX)."""
    tr = tr.take(sol.used, sol.frames)
    e = np.abs(bundle.predict(sol.rig, sol.R, sol.t, sol.P)[0] - tr.obs)
    return [float(np.nanquantile(e[..., k], 0.95) / 1.96) for k in (0, 2)]


def drive(job):
    """One drive end to end.  Returns a dict of numbers, or a reason."""
    log, path, look = job
    cv2.setNumThreads(1)
    try:
        p = plan(log, path)
        if isinstance(p, str):
            return dict(log=log, skipped=p)
        moving, stops = p
        bench, Rl, tl = supplied_rig(log)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(fetch, moving + [k.replace(LEFT, RIGHT) for k in moving]))
        prior = drift.prior(bench, SUPPLIED)
        t0 = time.time()
        start = tracks.level(bench, *pictures(moving[0]), prior, D_MAX)
        usable = np.ones(bench.size[::-1], bool)
        usable[BONNET:] = False
        tk, maps = tracks.Tracker(start, D_MAX, usable=usable), start.maps()
        for k in moving:
            tk.add(*tracks.rectify(start, *pictures(k), maps))
        sol = bundle.calibrate(tk.tracks(), start, prior)
        e = judge(sol.rig, bench, stops, Rl, tl)
        out = dict(log=log, moved=sol.moved, pairs=len(sol.frames), points=len(sol.used), scale=sol.scale,
                   sigma=sol.sigma_px(), notes=sol.notes, seconds=time.time() - t0, n=len(e), f=bench.f, B=bench.B,
                   noise=noise(sol, tk.tracks()))
        for name, m in (("near", (e[:, 0] < 70)), ("far", (e[:, 0] >= 70))):
            if m.sum() >= 40:
                b, a = e[m, 1], e[m, 2]
                out[name] = dict(n=int(m.sum()), before=float(np.median(b)), after=float(np.median(a)),
                                 scatter=float(1.4826 * np.median(np.abs(a - np.median(a)))))
        if look:
            picture(os.path.join(look, log[:8] + ".jpg"), sol, tk, moving, start)
        return out
    except ValueError as ex:                     # the solver declining is a result
        return dict(log=log, refused=str(ex))


def picture(path, sol, tk, moving, start):
    """The first pair's left picture with every point used, coloured by
    whether it was held to be standing still, and where it went."""
    tr = tk.tracks()
    I = cv2.cvtColor(tracks.rectify(start, *pictures(moving[sol.frames[0]]))[0], cv2.COLOR_GRAY2BGR)
    k0, k1 = sol.frames[0], sol.frames[min(1, len(sol.frames) - 1)]
    used = np.zeros(len(tr.obs), bool)
    used[sol.used] = True
    for i in np.where(np.isfinite(tr.obs[:, k0]).all(1) & np.isfinite(tr.obs[:, k1]).all(1))[0]:
        a, b = (tuple(int(q) for q in start.pix(*[float(z) for z in start.from_raw(*tr.obs[i, k])[:2]])) for k in (k0, k1))
        c = (0, 220, 0) if used[i] else (0, 0, 255)
        cv2.circle(I, a, 5, c, 2)
        cv2.line(I, a, b, c, 2)
    cv2.imwrite(path, cv2.resize(I, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))


def trusted(r, need_px):
    """What the product would act on: the residuals are explained by the
    stated noise, and the answer is known to what was asked for."""
    return r["scale"] < bundle.SCALE_TRUST and r["sigma"] < need_px


def main():
    global CACHE
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="directory for the footage; about 25 MB a drive")
    ap.add_argument("--drives", type=int, default=8, help="how many drives, 0 for every one there is")
    ap.add_argument("--path", type=float, default=20.0, help="m of driving to calibrate on")
    ap.add_argument("--need", type=float, default=0.15, help="px the calibration has to be known to")
    ap.add_argument("--look", help="directory for a picture of each drive's points")
    ap.add_argument("--out", help="write every drive's numbers here, as JSON")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    a = ap.parse_args()
    CACHE = os.path.abspath(a.cache)
    if a.look:
        os.makedirs(a.look, exist_ok=True)
    logs = [p.split("/")[-2] for p in listing(SPLIT, folders=True)]
    done, still = [], 0
    with mp.Pool(a.workers) as pool:
        for r in pool.imap(drive, [(l, a.path, a.look) for l in logs]):
            if "skipped" in r:
                still += r["skipped"] != "never stands still"
                continue
            done.append(r)
            if "refused" in r:
                print("%s  refused: %s" % (r["log"][:8], r["refused"][:110]), flush=True)
            else:
                show = lambda k: "%+.2f -> %+.2f" % (r[k]["before"], r[k]["after"]) if k in r else "      -       "
                print("%s  %5.1f m, %2d pairs, %4d points, sigma %.3f px%s | error before -> after, px: under 70 m %s, beyond %s  %s"
                      % (r["log"][:8], r["moved"], r["pairs"], r["points"], r["sigma"], "" if trusted(r, a.need) else " NOT TRUSTED",
                         show("near"), show("far"), "; ".join(r["notes"])[:80]), flush=True)
            if a.drives and len(done) >= a.drives:
                pool.terminate()
                break
    if a.out:
        with open(a.out, "w") as f:
            json.dump(done, f, indent=1)
    ok = [r for r in done if "refused" not in r and trusted(r, a.need)]
    print("\n%d drives, %d trusted, %d refused or not trusted, %d with nothing to use" % (len(done), len(ok), len(done) - len(ok), still))
    for k, what in (("near", "20 to 70 m"), ("far", "beyond 70 m")):
        b, c, s = (np.array([r[k][q] for r in ok if k in r]) for q in ("before", "after", "scatter"))
        if len(b):
            print("%-12s %2d drives: calibration error, px: supplied %.3f typical %.3f rms; after moving %.3f typical %.3f rms %.3f worst; "
                  "point-to-point scatter %.3f" % (what, len(b), np.median(np.abs(b)), np.sqrt(np.mean(b ** 2)), np.median(np.abs(c)),
                                                   np.sqrt(np.mean(c ** 2)), np.abs(c).max(), np.median(s)))
    if ok:
        print("a sighting's own noise, px: left %.2f, right %.2f (median drive)" % tuple(np.median([r["noise"] for r in ok], 0)))


if __name__ == "__main__":
    main()
