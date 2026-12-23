"""The live view: quick.py's ranges against a scene whose every range is known,
and live.py's page against a browser.

    python3 sim/scripts/stereo/check_live.py [-v] [--look DIR]

   1  matching in the pictures as they were taken is as true as straightening
      them first, and several times quicker
   2  a match is said of where its edges are.  Must fail: said of the middle
      of its window, on the ground close by
   3  the errors a look states are the errors it has
   4  what a finger is put on, anywhere and along the horizon: hardly ever
      something that is not there, and within the error stated.  Must fail:
      believing the one window under it.  On a post, the post.  Must fail:
      by the windows round it alone, which is the wall behind it
   5  the hills are `beyond`, and the sky and a covered lens are nothing
   6  how far apart two things are stands up to a calibration error that how
      far off they are does not
   7  a camera that has nodded or turned says so, however far, and states
      errors as large as the ones it then has
   8  what was tapped is followed from step to step
   9  the page's server: the part asked for, what is touched there, what goes
      wrong said in words, and rest when nobody is looking
  10  the walk at the press of a button, from the warning to a calibration
      that is right.  Must fail: pressing it and standing still
  11  the cameras: the right one is told the left one's exposure, one that can
      focus is set to far away, a pair not taken at one moment is taken again,
      word gets from one to the other, and what is wrong with them, a cable
      that works loose too, is said on the page (on a stand-in for Picamera2,
      which goes wrong the way the real one does in pretend/rehearse.py)
  12  the page, in a browser the size of a phone, where there is one
  13  from nothing: no calibration, cameras plugged in the wrong way round, and
      someone holding a bent board up as they are told: first the board, then
      ranges, then walking, and then it is right.  A misread rule costs no
      picture
  14  the same page in that browser, from the board to the ranges, with one
      camera upside down at first and the rule misread twice
  15  a program of the buyer's, by way of stereo_camera.py as the camera hands
      it out: the points of a look and what is at a pixel of its picture, how
      old they are, however long it thinks about them; never what was seen
      before a rest; and what is wrong, in words
  16  a robot of theirs: stereo_camera_ros.py sends on the same points, when
      they were taken and in a camera's axes, where there is ROS 2.  ROS_PYTHON
      is how to start a Python that has it, if python3 has not
  17  `example`, for someone with no camera: the wall it says is 100 m off is
      read 10 m wrong, with errors as large, and right once walked with

--look DIR keeps that browser's screenshots.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
from dataclasses import replace

from common import (BASELINE, BOARD, H, READOUT_S, Report, SQUARE, W, camera, corners, cv2, drift, held_up, lens_error, match, np, parallel, place, scene,
                    sheet_shot, shot, spread, step, tracks)
from stereo import quick, rig as rigs
from stereo.field import bench, live, pairs, stereo_camera, tasks

check = Report("check_live")
HERE = os.path.dirname(os.path.abspath(__file__))
SEED, TAPS = 3, 60
BOW = 2e-3                    # m: how far the board they are shown is from flat
POSTS = (1, 2, 4, 5)          # the places that posts are stood in as well
VIEWS = [(SEED, 0), (SEED, 1), (SEED, 2), (SEED, 3), (SEED, 4)] + [(p, k) for p in (1, 2, 4, 5) for k in (0, 2)]


def true_disparity(where, k, truth, belief, u, v):
    """px that `belief` ought to read at its straightened pixels (u, v) from
    step k of a place; 0 for the sky."""
    Z = scene.true_range(place(where), truth, belief, np.atleast_1d(np.asarray(u, float)), np.atleast_1d(np.asarray(v, float)), step(k))
    return belief.disparity(np.where(np.isfinite(Z), Z, 1e9))


def looked(job):
    """All that is asked of one view: a dict of errors in px."""
    where, k, (L, R) = job
    truth, _ = camera(SEED)
    q = quick.Quick(truth, tasks.d_max(truth))
    out, look = {}, q.look(L, R)
    want = lambda u, v: true_disparity(where, k, truth, truth, u, v)

    # 1, 3 ------------------------------------------------ the points of a look
    m = look.m
    px = np.hypot(np.maximum(m.sigma, quick.MATCH_PX), q.calibration_px(m.u, m.v, look.shift_px))
    out["look"] = np.stack([m.d - want(m.u, m.v), px], 1)
    out["shift"] = look.shift_px

    # 1, 2 ----------------------- the same corners in the raw and the straightened pictures, from the same start
    Ls, Rs = tracks.rectify(truth, L, R)
    c = match.corners(Ls, 1500, 16)
    u, v = np.floor(c).T + 0.5
    d0 = want(u, v)
    near = [want(u + a, v + b) for a, b in ((7, 0), (-7, 0), (0, 7), (0, -7))]           # which way the surface leans, where it is one
    dx, dy = (near[0] - near[1]) / 14, (near[2] - near[3]) / 14
    flat = (np.abs(near[0] + near[1] - 2 * d0) < 0.05) & (np.abs(near[2] + near[3] - 2 * d0) < 0.05) & (d0 > 2)
    u, v, d0, dx, dy = (a[flat] for a in (u, v, d0, dx, dy))
    raw, straight = quick.through(truth, L, R, u, v, d0, dx, dy), match.refine(Ls, Rs, u, v, d0, dx, dy)
    ok = raw.good() & straight.good()
    out["raw"] = np.stack([raw.d - (d0 + dx * (raw.u - u) + dy * (raw.v - v)), straight.d - d0], 1)[ok]
    # the ground, given the lean the rough map has for it
    g = ok & (dy > 0.3)
    m = q.exact(L, R, u[g], v[g], *look.surface.at(u[g], v[g]))
    at = lambda a, b: d0[g] + dx[g] * (a - u[g]) + dy[g] * (b - v[g])
    out["ground"] = np.stack([m.d - at(m.u, m.v), m.d - at(u[g], v[g])], 1)[m.good()]

    # 4 ------------------------------------------------------------------- taps
    rng = np.random.default_rng(100 * where + k)
    U, V = rng.uniform(0.08, 0.92, 2 * TAPS) * W, rng.uniform(0.15, 0.85, 2 * TAPS) * H
    V[TAPS:] = H / 2 + rng.uniform(-40, 40, TAPS)
    gu, gv = (g.ravel() for g in np.meshgrid(np.arange(-7, 8, 2.0), np.arange(-7, 8, 2.0)))
    def off(u, v, d):
        """From what is there, or, where that is something else a pixel on, from the nearest thing within half a window."""
        e = d - want(u, v)[0]
        if abs(e) > 1.5:
            near = d - want(u + gu, v + gv)
            e = near[np.argmin(np.abs(near))]
        return e
    rows, a_tap = [], 0.0
    for u, v in zip(U, V):
        t0 = time.perf_counter()
        r = q.read(look, u, v)
        a_tap += (time.perf_counter() - t0) / len(U)
        at = r and (r.u, r.v) == (u, v)                                # said of the very pixel, and so is the truth, or of a neighbour's
        near = np.abs(r.d - want(u + gu[np.abs(gu) + np.abs(gv) <= 2], v + gv[np.abs(gu) + np.abs(gv) <= 2])).min() if at else np.nan
        rows.append((off(r.u, r.v, r.d), np.hypot(r.match_px, r.calibration_px), 1.0, near) if r else (0.0, 1.0, 0.0, np.nan))
    out["taps"] = np.array(rows)
    # the hills, 2 km off: a finger on them, read on them
    U2, V2 = rng.uniform(0.08, 0.92, 400) * W, H / 2 + rng.uniform(-40, 0, 400)
    hill = lambda u, v: (want(np.add.outer(u, gu).ravel(), np.add.outer(v, gv).ravel()).reshape(-1, len(gu)) < truth.disparity(1500.0)).all(1)
    rs = [q.read(look, u, v) for u, v in list(zip(U2, V2)) if hill([u], [v])[0]][:12]
    out["hills"] = np.array([(r.least_m, r.range_m) for r in rs if r and hill([r.u], [r.v])[0]]).reshape(-1, 2)

    # the one window under each, wherever on its row it looks most alike
    d, _ = zip(*(q._search(look, np.floor([u]) + 0.5, np.floor([v]) + 0.5, v, 0.0) for u, v in zip(U, V)))
    m = quick.through(truth, L, R, U, V, np.concatenate(d), rows=look.rows)
    out["one window"] = np.array([off(a, b, c) for a, b, c in zip(m.u[m.good()], m.v[m.good()], m.d[m.good()])])

    # 1 ------------------------------------------------------------------- time
    t0 = time.perf_counter()
    for _ in range(3):
        q.look(L, R)
    t1 = time.perf_counter()
    l, r = tracks.rectify(truth, L, R)
    c = match.corners(l, 300, 12)
    match.match(l, r, c[:, 0], c[:, 1], q.d_max)
    out["time"] = (t1 - t0) / 3, time.perf_counter() - t1, a_tap
    return out


def on_posts(where):
    """A finger on posts 6 to 25 px wide that stand 12 to 120 m off in one of
    the places, each as light or dark, plain or mottled as it comes: rows of
    (whether what `read` says is the post, whether what the windows round it
    say is), 1 or 0, and NaN for no answer."""
    truth, _ = camera(SEED)
    rng = np.random.default_rng(1000 + where)
    leaves, posts = scene.dead_leaves(seed=70 + where), []
    leaves = leaves - leaves.mean()
    for x in rng.permutation(np.linspace(-0.52, 0.52, 26)):
        z, px, h = np.exp(rng.uniform(np.log(12), np.log(120))), rng.uniform(6, 25), rng.uniform(3, 9)
        paint = scene.Texture((rng.uniform(0.1, 0.9) + rng.uniform(0.03, 0.5) * leaves).astype(np.float32))
        posts.append(scene.Board(np.array([x * z, 1.6 - h / 2, z]), np.array([1.0, 0, 0]), np.array([0.0, 1, 0]), px * z / truth.f, h, paint,
                                 25 * truth.f / (px * z), tuple(rng.uniform(0, 900, 2))))
    among = scene.Scene(place(where).boards + posts)
    q = quick.Quick(truth, tasks.d_max(truth))
    look = q.look(*scene.shoot(among, truth, step(0), seed=where))
    u, rows = np.arange(100.5, W - 100), []
    for v in rng.uniform(0.25, 0.56, 80) * H:
        d = truth.disparity(np.minimum(scene.true_range(among, truth, truth, u, np.full(len(u), v), step(0)), 1e9))
        ends = np.concatenate([[0], np.where(np.abs(np.diff(d)) > 1)[0] + 1, [len(d)]])
        them = [(a, b) for a, b in zip(ends[1:-2], ends[2:-1]) if 6 <= b - a <= 25 and np.ptp(d[a:b]) < 0.2 and min(d[a] - d[a - 1], d[a] - d[b]) > 1]
        if them:
            a, b = them[rng.integers(len(them))]
            x = u[(a + b) // 2]
            r = q.read(look, x, v)
            half = quick.WINDOW // 2
            U, V = (g.ravel() for g in np.meshgrid(np.floor(x) + 0.5 + np.arange(-3, 4) * half, np.floor(v) + 0.5 + np.arange(-3, 4) * half))
            s = next(q._around(look, U, V, x, v), None)
            is_it = lambda e, px: float(abs(e) < max(5 * px, 0.5))
            rows.append((is_it(r.d - d[a], np.hypot(r.match_px, r.calibration_px)) if r else np.nan,
                         is_it(s[0][0] - d[a], np.hypot(s[1][0, 0] ** 0.5, 0.15)) if s else np.nan))
    return np.array(rows)


FAR_OFF = np.meshgrid(np.linspace(80, W - 80, 9), np.linspace(80, H - 80, 7))


def by_geometry(rig, belief):
    """(sideways px that `belief` is out for something far off, seen by `rig`;
    what a perfect look would see of that: its shift_px)."""
    x, y = rig.norm(*(g.ravel() for g in FAR_OFF))
    xl, yl, xr, yr = belief.from_raw(*rig.to_raw(x, y, x, y))
    m = match.Matches(*belief.pix(xl, yl), 0 * xl, (yr - yl) * belief.f, *[0 * xl] * 3)
    return abs(float(np.median(xl - xr))) * belief.f, quick.out_of_line(belief, m)[1]


def drifted(job):
    """One pair believed by a rig that has moved since: (how many points it
    still finds; what it sees of the movement, px; what it would see of it at
    those points if it matched them perfectly)."""
    (where, k), seed, (L, R) = job
    truth, _ = camera(SEED)
    belief = drift.drifted(truth, drift.Drift(), np.random.default_rng(7000 + seed))
    look = quick.Quick(belief, tasks.d_max(belief)).look(L, R)
    m = look.m
    x, y = belief.norm(m.u, m.v)
    left = belief.to_raw(x, y, x, y)[:2]
    x, y = truth.from_raw(*left, *left)[:2]
    right = truth.to_raw(x, y, x - true_disparity(where, k, truth, truth, *truth.pix(x, y)) / truth.f, y)[2:]
    _, yl, _, yr = belief.from_raw(*left, *right)
    return len(m.u), look.shift_px, quick.out_of_line(belief, replace(m, e=(yr - yl) * belief.f))[1]


# ================================================================ THE BROWSER
class Asking:
    """The page's server over a folder of pairs, or over `someone`, asked as a
    browser asks."""

    def __init__(self, rig_path, ps, every_s=0.05, someone=None, **kw):
        self.live = live.Live(rig_path, someone or live.Folder(ps, every_s), steps=len(ps), step_s=0.0, **kw)
        if someone:
            someone.live = self.live
        self.web = live.server(self.live, 0, "127.0.0.1")
        self.url = "http://127.0.0.1:%d/" % self.web.server_address[1]
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self.live.run, self.web.serve_forever)]
        for t in self.threads:
            t.start()

    def get(self, what="look", **q):
        with urllib.request.urlopen(self.url + what + ("?" + "&".join("%s=%r" % a for a in q.items()) if q else ""), timeout=30) as r:
            return json.loads(r.read())

    def post(self, what, **body):
        with urllib.request.urlopen(urllib.request.Request(self.url + what, json.dumps(body).encode()), timeout=30) as r:
            return json.loads(r.read())["done"]

    def until(self, true, patience_s=120.0):
        """The first look of which it is true."""
        t0, s = time.monotonic(), self.get()
        while not true(s):
            if time.monotonic() - t0 > patience_s:
                raise TimeoutError("never came: %s" % {k: v for k, v in s.items() if k != "jpg"})
            s = self.get(after=s.get("id", 0))
        return s

    def close(self):
        self.live.stop()
        self.web.shutdown()
        self.web.server_close()
        for t in self.threads:                                # one still inside OpenCV when Python ends takes Python down with it
            t.join(30)


class Someone:
    """In place of two cameras plugged in the other way round: someone who
    holds the board up as the guide asks, each time for three looks, and then
    takes the camera outside."""

    def __init__(self, views, outside, every_s=0.03, slow=3, tipped=0):
        """views: [(stage, (left picture, right picture))]; outside: what they
        look at from then on; slow: how many looks it takes them to see what
        each new stage asks for, and to try it the first time; tipped: for how
        many of the guide's first looks one camera is upside down."""
        self.views, self.outside, self.every_s, self.slow, self.tipped = list(views), outside, every_s, slow, tipped
        self.crossed, self.now, self.left, self.going, self.live = True, None, 0, False, None

    def swap(self):
        self.crossed = not self.crossed

    def rewind(self):
        self.outside.rewind()

    def pair(self):
        if not self.live.bench:
            return self.outside.pair()
        time.sleep(self.every_s)
        stage = self.live.guide and self.live.guide.stage or "both"
        if self.now and self.now[0] != stage and not self.going:
            self.going, self.left = True, self.slow                       # they are still where the last stage wanted them
        if not self.now or self.live.guide and self.left <= 0:
            self.left = self.slow if not self.now or self.going else 3
            self.now, self.going = next(v for v in self.views if v[0] == stage), False
            self.views.remove(self.now)
        self.left -= 1
        two = self.now[1][::-1] if self.crossed else self.now[1]
        if self.live.guide and self.tipped:
            self.tipped, self.left, two = self.tipped - 1, self.slow, (two[0], two[1][::-1, ::-1].copy())
        return (*two, dict(t=time.time(), sensor="imx219", cameras=(0, 1) if self.crossed else (1, 0)))

    def close(self):
        pass


def picture(s):
    import base64
    return cv2.imdecode(np.frombuffer(base64.b64decode(s["jpg"]), np.uint8), 0)


def the_server(ps, at, truth):
    """9: everything the page asks of it but the walk."""
    a = Asking(at("truth.json"), ps)
    try:
        s = a.get()
        W1, H1 = s["size"]
        im = picture(s)
        part = a.get(after=0, u=W / 2 + 300, v=1.0, w=W / 4)
        whole = quick.Quick(truth, 200.0)
        L = ps[0].read()[0]
        mine = whole.cut(types.SimpleNamespace(L=L), W / 2, H / 2, W, live.ACROSS)[0]
        a.live.source.rewind()
        check("page: the whole picture, straightened, 820 px across (9)", (W1, H1) == (W, H) and im.shape == mine.shape and s["view"] == [W / 2, H / 2, W, H],
              "%s %s" % (im.shape, s["view"]))
        check("page: or the part asked for, kept inside it (9)", part["view"] == [W / 2 + 300, H / 8, W / 4, H / 4] and picture(part).shape == im.shape,
              str(part["view"]))

        # touch something well off, on a look that is a few old by the time the finger lands
        s = a.get(after=s["id"])
        shown = next(k for k in a.live.kept if k.id == s["id"])
        i = int(np.argmin(np.abs(shown.look.range_m - 40.0)))
        u, v = float(shown.look.m.u[i]), float(shown.look.m.v[i])
        want = shown.quick.read(shown.look, u, v)
        a.until(lambda t: t["id"] >= s["id"] + 2)
        got = a.post("pin", id=s["id"], u=u, v=v)
        check("page: a finger is read on the picture it landed on (9)", want is not None and got and got["m"] == want.range_m, "%s, want %s" % (got, want))
        other = int(np.argmax(np.where(shown.look.range_m < 80, np.abs(shown.look.m.u - u), 0)))
        second = a.post("pin", id=s["id"], u=float(shown.look.m.u[other]), v=float(shown.look.m.v[other]))
        t = a.until(lambda t: len(t["pins"]) == 2 and all(p["at"] for p in t["pins"]), 20.0)
        check("page: what was touched is in the looks that follow, with how far it is to the one before (9)",
              [p["name"] for p in t["pins"]] == [got["name"], second["name"]] and t["pins"][1].get("gap", {}).get("to") == got["name"], str(t["pins"]))
        a.post("unpin", name=got["name"])
        t = a.get(after=t["id"])
        check("page: and is gone when it is taken away (9)", [p["name"] for p in t["pins"]] == [second["name"]], str(t["pins"]))
        none = a.post("pin", id=t["id"], u=W / 2, v=12.0)
        check("page: nothing is pinned where there is nothing (9)", none is None, str(none))

        # the cameras fail, say so, and come back
        whole_pair, a.live.source.pair = a.live.source.pair, lambda: (_ for _ in ()).throw(RuntimeError("the two cameras are 3.0 ms apart and stay there"))
        t0 = time.monotonic()
        while not (s := a.get(after=1e9)).get("trouble") and time.monotonic() - t0 < 20:
            pass
        a.live.source.pair = whole_pair
        t = a.until(lambda t: not t["trouble"] and "jpg" in t, 20.0)
        check("page: what goes wrong is said in words, and got over (9)", "3.0 ms" in s.get("trouble", "") and "jpg" in t, s.get("trouble", ""))
        try:
            a.get("etc/passwd")
            code = 200
        except urllib.error.HTTPError as e:
            code = e.code
        with urllib.request.urlopen(a.url) as r:
            page = r.read().decode()
        check("page: is served, and nothing else is (9)", code == 404 and "<canvas" in page and "http://" not in page and "https://" not in page, "%d" % code)
    finally:
        a.close()

    # nobody asks: it stops looking, and starts again for the next who does
    keep, live.IDLE_S = live.IDLE_S, 0.4
    a = Asking(at("truth.json"), ps)
    try:
        a.get()
        time.sleep(1.2)
        n = a.live.kept[-1].id
        time.sleep(0.8)
        still = a.live.kept[-1].id == n
        s = a.get(after=n)
        check("page: it rests when nobody is looking, and wakes (9)", still and s["id"] > n, "%d then %d" % (n, s["id"]))
        first = live.server(a.live, 0)
        try:
            live.serve(at("truth.json"), at("walk"), None, tasks.NEAREST, None, first.server_address[1], None, print=lambda s: None)
            said = "nothing"
        except RuntimeError as e:
            said = str(e)
        first.server_close()
        check("page: started twice, the second time says so (9)", "running already" in said, said)
    finally:
        a.close()
        live.IDLE_S = keep


def a_program(ps, at):
    """15: another computer's side of it."""
    trouble = lambda f, *a, **kw: said(f, *a, by=stereo_camera.Trouble, **kw)
    a = Asking(at("truth.json"), ps, 0.1)
    port = a.web.server_address[1]
    camera = stereo_camera.Camera("127.0.0.1", port)
    try:
        look = camera.look()
        shown = next(k for k in a.live.kept if k.id == look.id)
        q, m = shown.quick, shown.look.m
        p = np.array(look.points)
        u, v, beyond, x, y, z, r, e = p.T
        check("program: gets every point of a look, where it is in the picture and in metres from the left lens: right, down and forward (15)",
              len(p) == len(m.u) > 100 and np.allclose(r, shown.look.range_m, atol=1e-3) and np.allclose(e, shown.look.sigma_m, atol=1e-3)
              and np.allclose(np.sqrt(x ** 2 + y ** 2 + z ** 2), r, rtol=1e-3) and look.size == (W, H)
              and np.allclose(look.f * x / z + W / 2, m.u, atol=0.6) and np.allclose(look.f * y / z + H / 2, m.v, atol=0.6), "%d points" % len(p))
        im = cv2.imdecode(np.frombuffer(look.picture(), np.uint8), cv2.IMREAD_UNCHANGED)
        mine = q.cut(shown.look, W / 2, H / 2, W, W)[0]
        check("program: and its picture, all of it, straight as the points have it (15)", im.shape == (H, W) and np.abs(im.astype(float) - mine).mean() < 2.0,
              "%s, %.1f grey levels off" % (im.shape, np.abs(im.astype(float) - mine).mean()))
        # it thinks about that picture until the camera has forgotten the looks round it
        other = camera.look()
        while a.live.kept[0].id <= other.id:
            last = camera.look()
        i = int(np.argmin(np.abs(shown.look.range_m - 40.0)))
        got, want = look.at(m.u[i], m.v[i]), q.read(shown.look, m.u[i], m.v[i])
        check("program: a pixel of it is read in that look, eight looks on; of one whose picture it never had it is told that that is gone (15)",
              abs(got.range - want.range_m) < 1e-3 and abs(got.error - want.sigma_m) < 1e-3 and "not kept" in trouble(other.at, 800, 600)
              and last.id > other.id > look.id, "%s, want %s; %s" % (got, want, trouble(other.at, 800, 600)))
        hill = next((h for h in (look.at(x, y) for y in np.arange(H / 2 - 40, H / 2, 6.0) for x in np.arange(100.0, W - 100, 40.0)) if h and h.range == np.inf), None)
        check("program: the sky is None, and hills have no range but something they are beyond (15)", look.at(W / 2, 12.0) is None and hill and hill.beyond > 300, str(hill))
        check("program: every point is beyond what lies two of its errors nearer (15)", np.allclose(beyond, r / (1 + 2 * e / r), atol=2e-3) and got.beyond < got.range - got.error,
              str(got))

        # how old
        was, a.live.source.pair = a.live.source.pair, lambda: (lambda L, R, meta: (L, R, dict(meta, t=meta["t"] - 7.0)))(*was())
        t0, w0 = time.monotonic(), time.time()
        while (look := camera.look()).age < 7 and time.monotonic() - t0 < 20:
            pass
        time.sleep(0.3)
        check("program: is told when the pictures were taken, not when they were looked at, by its own clock and by the camera's (15)",
              7.3 < look.age < 9 and abs(w0 - 7 - look.time) < 3, "%.2f s old; %.2f s before it was asked" % (look.age, w0 - look.time))
        a.live.source.pair = was

        # switched off and on, it counts from one again
        camera.last = 5000
        t0 = time.monotonic()
        look, s = camera.look(), a.get(after=5000)
        check("program: goes on when the camera has been switched off and on, and so does the page (15)", look.id < 5000 and "jpg" in s and time.monotonic() - t0 < 3,
              "after %.1f s" % (time.monotonic() - t0))

        # what goes wrong
        a.live.source.pair = lambda: (_ for _ in ()).throw(RuntimeError("the two cameras are 3.0 ms apart and stay there"))
        t0, why = time.monotonic(), ""
        while not why and time.monotonic() - t0 < 20:
            why = trouble(next, camera)
        a.live.source.pair = was
        while (again := trouble(next, camera)) and time.monotonic() - t0 < 20:
            time.sleep(0.1)
        whys = [why, trouble(camera.ask, "range", u="here"), trouble(camera.ask, "ranges", near=3), trouble(camera.ask, "etc/passwd"),
                trouble(stereo_camera.Camera("127.0.0.1", 9).look)]
        check("program: what is wrong is said in words, and got over (15)", not again and [w in y for w, y in zip(
            ("3.0 ms", "u=here", "near=3", "is not the camera", "nothing answers at http://127.0.0.1:9/"), whys)] == [True] * 5, str(whys))

        # the file as the camera hands it out, run on a computer that has nothing else
        os.makedirs(at("elsewhere"))
        with open(at("elsewhere/stereo_camera.py"), "wb") as f:
            f.write(camera.ask("stereo_camera.py"))
        p = subprocess.Popen([sys.executable, "-I", "-S", "-u", at("elsewhere/stereo_camera.py"), "127.0.0.1", str(port)], stdout=subprocess.PIPE, text=True)
        lines = [p.stdout.readline() for _ in range(3)]
        p.terminate()
        p.wait()
        check("program: the file it copies runs with nothing but Python, and says what is in the middle (15)",
              all(re.search(r"^ *\d+ things measured, \d\.\d s ago\.  In the middle: [\d.]+ m, give or take", l) for l in lines), str(lines))
    finally:
        a.close()

    # nobody asked for a while: what it saw then is not what it sees
    keep, live.IDLE_S = live.IDLE_S, 0.4
    a = Asking(at("truth.json"), ps)
    camera = stereo_camera.Camera("127.0.0.1", a.web.server_address[1])
    try:
        first = camera.look()
        time.sleep(1.5)
        seen = a.live.kept[-1].id
        look = stereo_camera.Camera("127.0.0.1", a.web.server_address[1]).look()
        check("program: after a rest it waits for a new look (15)", look.id > seen >= first.id and look.age < 1.0, "%d, then %d, %.1f s old" % (seen, look.id, look.age))
    finally:
        a.close()
        live.IDLE_S = keep
    a = Asking(at("no/rig.json"), ps)
    try:
        why = trouble(stereo_camera.Camera("127.0.0.1", a.web.server_address[1]).look)
        check("program: with no calibration it is sent to the page (15)", "not calibrated yet" in why, why)
    finally:
        a.close()


def a_robot(ps, at):
    """16"""
    ros = os.environ.get("ROS_PYTHON", "python3").split()
    if subprocess.run(ros + ["-c", "import rclpy"], capture_output=True).returncode:
        print("  --   robot: the ROS 2 node (16): not tried, there is no ROS 2 here")
        return
    alone = dict(os.environ, ROS_DOMAIN_ID=str(1 + os.getpid() % 100), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")      # no real robot is to hear it
    keep, live.IDLE_S = live.IDLE_S, 0.4
    os.makedirs(at("robot"))
    a = Asking(at("built.json"), ps, 0.3, out=at("robot/rig.json"))                       # not walked with yet, and moved since
    for name in live.CLIENTS:
        with urllib.request.urlopen(a.url + name) as r, open(at("robot/" + name), "wb") as f:
            f.write(r.read())
    looks, see = {}, a.live.see
    def noted(*b):
        see(*b)
        k = a.live.kept[-1]
        looks[k.id] = k, time.time() - (time.monotonic() - k.taken)
    a.live.see = noted
    node = subprocess.Popen(ros + ["-u", at("robot/stereo_camera_ros.py"), "--ros-args", "-p", "host:=127.0.0.1", "-p", "port:=%d" % a.web.server_address[1]],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True, env=alone)
    try:
        time.sleep(3.0)
        idle = len(looks)
        p = subprocess.run(ros + [os.path.join(HERE, "ros_listener.py"), "20"], capture_output=True, text=True, timeout=60, env=alone)
        heard = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else dict(points=[], pictures=[], info=[])
        t = a.until(lambda t: t["walk"]["state"] != "none", 10.0)
        time.sleep(1.0)
    finally:
        os.killpg(node.pid, signal.SIGINT)
        try:
            log = node.communicate(timeout=10)[0]
        except subprocess.TimeoutExpired:
            os.killpg(node.pid, signal.SIGKILL)
            log = "it does not stop"
        a.close()
        live.IDLE_S = keep
    off = []
    for stamp, frame, them in heard["points"]:
        k, taken = min(looks.values(), key=lambda q: abs(q[1] - stamp))
        m, them = k.look.m, np.array(them)
        z = k.quick.rig.range(m.d)
        want = np.stack([*(q * z for q in k.quick.rig.norm(m.u, m.v)), z, k.look.sigma_m], 1)
        off.append((abs(stamp - taken), np.abs(them - want).max() if len(them) == len(want) else np.inf, frame))
    check("robot: hears every point of a look, right, down and forward, with its error (16)", len(off) >= 3 and max(o[1] for o in off) < 2e-2
          and {o[2] for o in off} == {"stereo_camera_optical"}, "%s; %s" % (off[:3], (p.stderr + log)[-400:]))
    check("robot: with the time the pictures were taken, to what a picture takes itself (16)", off and max(o[0] for o in off) < READOUT_S, str([o[0] for o in off]))
    ims = [cv2.imdecode(np.frombuffer(bytes.fromhex(jpg), np.uint8), cv2.IMREAD_UNCHANGED) for *_, jpg in heard["pictures"]]
    info = heard["info"][:1] and heard["info"][0]
    times = [{h[0] for h in heard[k]} for k in ("points", "pictures", "info")]
    check("robot: and the picture, and how the points lie on it, of the same looks (16)", len(ims) >= 3 and all(im.shape == (H, W) for im in ims) and info
          and info[2:4] == [W, H] and abs(info[4][0] - rigs.read(at("built.json")).f) < 1e-6 and info[4][2::3][:2] == [W / 2 - 0.5, H / 2 - 0.5] and len(set.intersection(*times)) >= 3,
          "%s; %d looks have all three" % (info and info[4], len(set.intersection(*times))))
    check("robot: can have it calibrate itself, and is told that it should (16)", heard.get("walk", [False])[0] is True and t["walk"]["state"] != "none"
          and "the errors are" in log, "%s; %s; %s" % (heard.get("walk"), t["walk"], log[-300:]))
    check("robot: and the camera rests while nobody listens, and the node stops when it is told to (16)", idle < 5 and "does not stop" not in log and "Traceback" not in log,
          "%d looks in the three seconds before anyone did, which is time for ten; %s" % (idle, log[-300:]))


def the_walk(ps, at, truth):
    """10: the button, with a camera that has moved since the bench."""
    want = 1 / true_disparity(SEED, 0, truth, truth, W / 2, H / 2)[0]
    a = Asking(at("built.json"), ps, 0.2, out=at("walked.json"))
    try:
        s = a.get()
        first = s["middle"]
        a.post("walk")
        seen = []
        t = a.until(lambda t: seen.append(t["walk"]) or t["walk"]["state"] in ("good", "refused"))
        steps = [w["taken"] for w in seen if w["state"] == "walking"]
        check("walk: it warns, counts the steps, and works it out beside the picture (10)",
              s["moved"] and steps == sorted(steps) and any(w["state"] == "working" for w in seen), "%s" % [w["state"] for w in seen][::3])
        a.live.source.rewind()
        t = a.until(lambda t: not t["moved"], 20.0)
        rig = rigs.read(at("walked.json"))
        e = [rigs.misread(truth, r, np.array([[0.0, 0.0, 100.0]]))[0][0] for r in (rigs.read(at("built.json")), rig)]
        check("walk: and what it then believes is right (10)", t["walk"]["state"] == "good" and abs(e[1]) < tasks.CALIBRATION_FLOOR_PX,
              "%s; error at 100 m %.2f px before, %.3f after; %s then %s in the middle, 1/d %.3f" % (t["walk"], e[0], e[1], first, t["middle"], want))
        kept = a.live.walk_to
        check("walk: the pictures it was worked out from are kept beside it (10)", len(pairs.load(kept)) == a.live.steps
              and os.path.dirname(kept) == os.path.join(os.path.dirname(at("walked.json")), "walks"), kept)
    finally:
        a.close()
    # the same button, and nobody walks
    before = open(at("built.json")).read()
    a = Asking(at("built.json"), ps[:1] * 5, 0.2)
    try:
        stereo_camera.Camera("127.0.0.1", a.web.server_address[1]).walk()
        t = a.until(lambda t: t["walk"]["state"] in ("good", "refused"))
        check("must fail: standing still, and the old calibration is kept (10)", t["walk"]["state"] == "refused" and open(at("built.json")).read() == before
              and t["moved"], str(t["walk"]))
    finally:
        a.close()


def drawing(at):
    """17, begun beside the others: it takes half a minute."""
    return subprocess.Popen([sys.executable, "-m", "stereo.field", "example", at("example")], cwd=os.path.join(HERE, "..", ".."), stdout=subprocess.PIPE, text=True)


def the_example(at, drawn):
    """17"""
    said = drawn.communicate(timeout=100)[0]
    type_this = re.search(r"python3 -m stereo\.field live --from (\S+) --rig (\S+)", said)
    far = [100.0 - 0.9 * k for k in range(6)]                           # the wall, and a stride of 0.9 m each time
    ps = pairs.load(type_this[1])
    a = Asking(type_this[2], ps, 0.2)
    try:
        reads = lambda s: (s["middle"]["m"], s["middle"]["s"])
        first = a.get()
        a.post("walk")
        t = a.until(lambda t: t["walk"]["state"] in ("good", "refused"))
        after = []
        for _ in range(6):
            t = a.get(after=t["id"])
            after.append(reads(t))
        check("example: the wall is said to be a tenth nearer than it is, give or take as much (17)", len(ps) == 6 and "100 m away in the first and 96 in the last" in said
              and first["moved"] and 80 < reads(first)[0] < 92 and 8 < reads(first)[1] < 20, "%s; %s" % (reads(first), said[-200:]))
        check("example: and once walked with, where it is (17)", t["walk"]["state"] == "good" and not t["moved"]
              and all(min(abs(m - z) for z in far) < 2 * e < 6 for m, e in after), "%s; %s" % (t["walk"], np.round(after, 1).tolist()))
    finally:
        a.close()


def from_nothing(ps, at, truth, built, views):
    """13: the whole of the first afternoon."""
    a = Asking(at("first/rig.json"), ps, someone=Someone(views, live.Folder(ps, 0.05)))
    try:
        s = a.get()
        with urllib.request.urlopen(a.url + "board.pdf") as r:
            kind, page = r.headers["Content-Type"], r.read()
        check("from nothing: it shows both pictures, asks for the board and has it to print (13)",
              s["bench"] == dict(state="ask", back=False, square=1e3 * SQUARE) and s["size"] == [2 * W, H] and kind == "application/pdf" and page[:5] == b"%PDF-",
              "%s %s" % (s["bench"], s["size"]))
        no = [a.post("bench", square=3300, apart=950), a.post("bench", square=33, apart=9.5)]
        check("from nothing: measures that cannot be right are not taken (13)", all(no) and a.get(after=a.get()["id"])["bench"]["state"] == "ask", str(no))
        a.post("bench", square=1e3 * SQUARE, apart=1e2 * BASELINE)                  # read off the side of the rule that has centimetres
        told = []
        b = a.until(lambda t: told.append(t["bench"]) or t["bench"]["state"] == "ask" and t["bench"].get("why"))["bench"]
        taken = lambda: sum(len(os.listdir(at("first/boards/" + d))) for d in os.listdir(at("first/boards")))
        n = taken()
        a.post("bench", square=1e3 * SQUARE, apart=1e3 * BASELINE)
        t = a.until(lambda t: "bench" not in t)
        check("from nothing: the rule read in centimetres: the board knows better, and put right the same pictures will do (13)",
              "rule says 95 mm" in b["why"] and taken() == n, "%s; %d files, then %d" % (b["why"], n, taken()))
        said = [b for b in told if b["state"] == "showing"]
        stages, words = [b["asked"] for b in said], {b["word"] for b in said}
        kept = [b["kept"] for b in said]
        check("from nothing: led through both cameras, the left and the right, it says what it sees and counts what it keeps (13)",
              stages == sorted(stages, key="both L R".split().index) and set(stages) == {"both", "L", "R"} and {"moving", "got", "had"} <= words
              and kept == sorted(kept) and kept[-1] > 12, "%s; %s; %d kept" % (sorted(set(stages)), sorted(words), kept[-1]))
        rig = rigs.read(at("first/rig.json"))
        e = [lens_error(rig.bench_left, built.left), lens_error(rig.bench_right, built.right)]
        boards = os.listdir(at("first/boards"))
        again = bench.calibrate(pairs.load(at("first/boards/" + boards[0])), BOARD, SQUARE, BASELINE)
        check("from nothing: and there is a calibration, of the cameras the right way round (13)",
              max(e) < 0.5 and rig.cameras == (1, 0) and rig.rolling and abs(rig.B - BASELINE) < 1e-9, "lenses %.2f and %.2f px out; cameras %s" % (*e, rig.cameras))
        check("from nothing: the same as `bench` makes of the pictures it has kept (13)", len(boards) == 1 and np.allclose(again.bench_b, rig.bench_b, atol=1e-4)
              and abs(again.bench_left.fx - rig.bench_left.fx) < 0.1 and again.cameras == rig.cameras, "%d folders; %s and %s; %.3f and %.3f" % (
                  len(boards), again.bench_b, rig.bench_b, again.bench_left.fx, rig.bench_left.fx))
        a.post("walk")
        b = a.until(lambda t: t["walk"]["state"] in ("good", "refused"))
        t2 = a.until(lambda t: not t["rough"] and not t["moved"], 20.0)
        e = [rigs.misread(truth, r, np.array([[0.0, 0.0, 100.0]]))[0][0] for r in (rig, rigs.read(at("first/rig.json")))]
        check("from nothing: it calls that rough, and once walked it is right (13)", t["rough"] and b["walk"]["state"] == "good" and abs(e[1]) < tasks.CALIBRATION_FLOOR_PX,
              "at 100 m %.2f px out off the board, %.3f after walking; good to %.1f m, then %.1f" % (*e, t["hundred"], t2["hundred"]))
        a.post("bench")
        t = a.until(lambda t: "bench" in t, 20.0)
        a.post("bench", leave=True)
        t2 = a.until(lambda t: "bench" not in t, 20.0)
        check("from nothing: the board can be asked for again, and left again (13)", t["bench"]["state"] == "ask" and t["bench"]["back"] and t2.get("hundred", 0) > 0, "%s then %s" % (
            t["bench"], {k: v for k, v in t2.items() if k not in ("jpg", "dots")}))
    finally:
        a.close()


def said(f, *a, by=RuntimeError, **kw):
    """What it says is wrong, or nothing."""
    try:
        f(*a, **kw)
    except by as e:
        return str(e)
    return ""


# ================================================================ THE CAMERAS
def stand_in(log, found=(2,), model="imx219", old=False):
    """Modules with the names capture.py imports from Picamera2 and libcamera,
    and cameras that note what they are told and go wrong as the real ones do
    (pretend/rehearse.py has those).  found: how many there are, each time
    that is asked, and from then on; old: before SyncMode."""
    found = list(found)

    class Request:
        def __init__(self, cam, t):
            self.cam, self.t = cam, t

        def get_metadata(self):
            return dict(SensorTimestamp=self.t, ExposureTime=self.cam.exposure, AnalogueGain=1.5, SensorTemperature=40.0)

        def make_array(self, _):
            w, h = self.cam.size
            return np.full((h * 3 // 2, w + 8), 100, np.uint8)            # YUV420, with a stride wider than the picture

        def release(self):
            pass

    class Picamera2:
        sensor_resolution = (3280, 2464)
        camera_controls = dict({} if old else {"SyncMode": None}, FrameDurationLimits=(23895, 11767556, None), **{"LensPosition": None} if model == "imx708" else {})
        open, begun = set(), []
        silent, dead, busy = set(), set(), set()                          # whose cable is loose, before it is started and while it runs; what others use
        late = []                                                         # s, the next pictures of the right one after the left one's
        way_s = 0.0                                                       # how long a picture is on its way

        def __init__(self, k):
            if k in self.busy:
                raise RuntimeError("Camera __init__ sequence did not complete.") from RuntimeError("Failed to acquire camera: Device or resource busy")
            self.k, self.exposure, self.lost = k, 5000, False
            self.open.add(k)

        @staticmethod
        def global_camera_info():
            return [dict(Model=model)] * (found.pop(0) if len(found) > 1 else found[0])

        def create_still_configuration(self, main, buffer_count, controls):
            self.begun.append(controls)
            return main

        def configure(self, c):
            self.size = c["size"]

        def start(self):
            if self.k in self.dead:
                raise RuntimeError("Failed to start camera: Remote I/O error")

        def cancel_all_and_flush(self):
            pass

        def close(self):
            self.open.remove(self.k)

        def capture_request(self, wait, flush):
            self.exposure += 100 if self.k == 0 else 0                    # it is getting darker
            return Request(self, flush + (int(1e9 * self.late.pop(0)) if self.k and self.late else 1000 * self.k))

        def capture_metadata(self, wait):
            return Request(self, 0).get_metadata()

        def wait(self, job, timeout):
            if self.k in self.silent or self.lost:
                self.lost = True                                          # libcamera gives it up for good: it has to be opened again
                time.sleep(timeout)
                raise TimeoutError
            time.sleep(self.way_s)
            return job

        def set_controls(self, c):
            log.append((self.k, c))

    enum = types.SimpleNamespace(Server=1, Client=2)
    controls = types.SimpleNamespace(rpi=types.SimpleNamespace(SyncModeEnum=enum), AeExposureModeEnum=types.SimpleNamespace(Short=1),
                                     AfModeEnum=types.SimpleNamespace(Manual="by hand"))
    return {"picamera2": types.SimpleNamespace(Picamera2=Picamera2), "libcamera": types.SimpleNamespace(controls=controls)}


def the_cameras(at):
    """11"""
    from stereo.field import capture

    def plugged_in(log=None, **kw):
        them = stand_in([] if log is None else log, **kw)
        sys.modules.update(them)
        return them["picamera2"].Picamera2

    ways, capture.heard, capture.STUCK_S = networks(capture), lambda: True, 0.2
    if ways is None:
        print("  --   cameras: whether word gets from one to the other (11): not tried, only Linux as root can take its network away")
    else:
        check("cameras: with no network word does not get from one to the other, and what it then says to type puts that right (11)", ways == [False, True], str(ways))

    told = {}
    for hold in (True, False):
        log = []
        plugged_in(log)
        cams = capture.Cameras(size=(W, H), settle_s=0.0, hold=hold)
        for _ in range(3):
            L, R, meta = cams.pair()
        cams.close()
        told[hold] = [(k, c["ExposureTime"], c["AeEnable"]) for k, c in log], L.shape, meta["exposure_us"]
    log = []
    them = plugged_in(log)
    cams = capture.Cameras(shrink=2, settle_s=0.0, hold=False)
    cams.swap()
    log.clear()
    meta = [cams.pair()[2] for _ in range(2)]
    them.way_s, t0 = 0.2, time.time()
    t = cams.pair()[2]["t"]
    check("cameras: a pair has the time it was taken, not the time it came (11)", abs(t - t0) < 0.1 < 0.3 < time.time() - t0,
          "%.3f s after it was asked for; it came %.3f after" % (t - t0, time.time() - t0))
    cams.close()
    del log[2:]
    check("cameras: swapped, the other one is the left one and finds the exposure (11)",
          [m["cameras"] for m in meta] == [(1, 0)] * 2 and [k for k, _ in log] == [0, 0] and cams.size == (1640, 1232)
          and meta[0]["readout_us"] == 23895, "%s, told %s" % (meta[-1], log))
    check("cameras: held, both are given one exposure and left with it (11)", told[True][0] == [(0, 5100, False), (1, 5100, False)] and told[True][1] == (H, W),
          str(told[True]))
    check("cameras: looking about, the left is left to find it and the right is told each time (11)",
          told[False][0] == [(1, 5100, False), (1, 5200, False), (1, 5300, False), (1, 5400, False)] and told[False][2] == 5400, str(told[False]))

    focus = {}
    for model in ("imx219", "imx708"):
        them = plugged_in(model=model)
        capture.Cameras(shrink=2, settle_s=0.0).close()
        focus[model] = [(c.get("AfMode"), c.get("LensPosition")) for c in them.begun]
    check("cameras: one that can focus is set to far away, and one that cannot is not asked to (11)",
          focus == dict(imx219=[(None, None)] * 2, imx708=[("by hand", 0.0)] * 2), str(focus))

    # out of step to begin with; then again while it runs; then for good
    them = plugged_in()
    them.late[:] = [0.04, 0.02, -0.0003]
    cams = capture.Cameras(settle_s=0.0)
    left = len(them.late)
    them.late[:] = [0.0003]
    apart = [cams.pair()[2]["apart_us"] for _ in range(2)]
    them.late[:] = [0.05] * 10 ** 5
    t0 = time.monotonic()
    never = said(cams.together, 0.1)
    took = time.monotonic() - t0
    capture.heard = lambda: False
    nowhere = said(cams.together, 0.0)
    cams.close()
    check("cameras: a pair not taken at one moment is taken again, and that they stay apart is said, and why (11)",
          left == 0 and np.allclose(apart, 1.0) and never.startswith("the two cameras are 50.0 ms apart") and took < 1.0 and "ip route add" in nowhere,
          "%s us; %r after %.1f s; %r" % (apart, never, took, nowhere))
    none = said(capture.Cameras, settle_s=0.0), len(them.open)
    capture.heard = lambda: True
    check("cameras: with no way for word between them they are not started (11)", none == (capture.NOWHERE, 0), str(none))

    said_of = {}
    for what, kw, wrong in (("old", dict(old=True), {}), ("busy", {}, dict(busy=1)), ("dead", {}, dict(dead=1))):
        them = plugged_in(**kw)
        for name, k in wrong.items():
            getattr(them, name).add(k)
        said_of[what] = said(capture.Cameras, settle_s=0.0), len(them.open)
    check("cameras: when they cannot be started that is said, and they are let go of (11)",
          [said_of[k] == (said_of[k][0], 0) and w in said_of[k][0] for k, w in (("old", "update"), ("busy", "1 will not open: Failed to acquire camera"), ("dead", "connector 1"))]
          == [True] * 3, str(said_of))

    them = plugged_in(found=(1, 1, 2))
    a = Asking(at("none/rig.json"), [], someone=lambda: capture.Cameras(shrink=2, settle_s=0.0, hold=False))
    try:
        s = a.get()
        t = a.until(lambda t: "jpg" in t, 20.0)
        check("cameras: with one of them missing the page is there, and says so until it is not (11)",
              s["trouble"].startswith("1 of the two cameras found") and not t["trouble"] and t["bench"]["state"] == "ask", s["trouble"])
        loose = {}
        for which in ((1,), (0,), (0, 1)):
            them.silent.update(which)
            loose[which] = a.until(lambda t: t["trouble"])["trouble"]
            them.silent.clear()
            a.until(lambda t: not t["trouble"] and "jpg" in t)
        check("cameras: a cable that works loose is said to have, on the page, and it goes on once it is back (11)",
              ["connector 1" in loose[1,], "connector 0" in loose[0,], "either" in loose[0, 1]] == [True] * 3, str(loose))
    finally:
        a.close()
    for name in ("picamera2", "libcamera"):
        del sys.modules[name]


def networks(capture):
    """Whether capture.heard says word gets round on a computer that has no
    network, and on the same one once what it says to type has been typed;
    None if this one cannot be tried."""
    typed = re.search(r"sudo (ip route .*?)  ", capture.NOWHERE)[1]
    said = []
    for first in ("true", typed):
        try:
            p = subprocess.run(["unshare", "-n", "sh", "-c", 'ip link set lo up && %s && exec "$0" -c "from stereo.field import capture; print(capture.heard())"' % first,
                                sys.executable], cwd=os.path.join(HERE, "..", ".."), capture_output=True, text=True, timeout=30)
        except OSError:
            return None
        if p.returncode:
            return None
        said.append(p.stdout.strip() == "True")
    return said


def in_a_browser(script, a, keep):
    """(what the script says of the page `a` serves, what went wrong), or None
    if this computer has no browser to be a phone with."""
    try:
        p = subprocess.run(["node", os.path.join(HERE, script), a.url, keep or "-"], capture_output=True, text=True, timeout=100)
    except (OSError, subprocess.TimeoutExpired) as e:
        p = types.SimpleNamespace(stdout="", stderr=str(e), returncode=3)
    finally:
        a.close()
    if "Cannot find module 'playwright'" in p.stderr or p.returncode == 3 and "node" in p.stderr:
        return None
    try:
        return json.loads(p.stdout.strip().splitlines()[-1]), p.stderr[-300:]
    except (IndexError, ValueError):
        return {}, p.stderr[-300:]


def the_page(ps, at, views, keep):
    """12, 14"""
    got = in_a_browser("live_page.js", Asking(at("truth.json"), ps, 0.3), keep)
    if got is None:
        print("  --   the page itself (12, 14): not tried, this computer has no node with playwright")
        return
    g, wrong = got
    check("browser: the page comes up with a range in the middle and no errors (12)", g.get("errors") == [] and g.get("middle", "").replace(",", "").startswith("1"),
          "%s %s" % (g, wrong))
    check("browser: a touch puts a pin there and lists it, the cross taking it away again (12)", g.get("pins") == [1, 2, 1], str(g.get("pins")))
    check("browser: pinching and the buttons go closer, and what was between the fingers stays there (12)",
          g.get("zoom") == ["4×"] and g.get("pinch", 0) > 1.5 and g.get("held", 99) < 2.0, str({k: g.get(k) for k in ("zoom", "pinch", "held")}))
    check("browser: nothing sticks out sideways, upright or on its side (12)", g.get("spill") == [0, 0], str(g.get("spill")))

    g, wrong = in_a_browser("live_board.js", Asking(at("second/rig.json"), ps, someone=Someone(views, live.Folder(ps, 0.3), 0.15, 14, 14)), keep)
    check("browser: with no calibration it opens on the board, and does not start without its measures (14)",
          g.get("errors") == [] and g.get("square") == "33" and "millimetres" in g.get("refused", ""), "%s %s" % ({k: g.get(k) for k in ("errors", "square", "refused")}, wrong))
    said = g.get("said", [])
    check("browser: it says what to do as it goes, aloud too, and beeps for every picture (14)",
          all(any(w in q for q in said) for w in ("upside down", "on your right", "on your left", "dark", "Lean it", "Got it", "That is all")) and "on your right" in " ".join(g.get("aloud", []))
          and g.get("beeps", 0) > 12, "%s; aloud %s; %s beeps" % (said, g.get("aloud"), g.get("beeps")))
    check("browser: measures the board does not agree with, and each time why, the latest one (14)",
          ["rule says %d mm" % mm in q for mm, q in zip((95, 850), g.get("blamed", []))] == [True, True], str(g.get("blamed")))
    check("browser: and goes on to the ranges by itself (14)", g.get("middle", "").replace(",", "").startswith("1") and "roughly right" in g.get("notes", ""),
          "%s; %s" % (g.get("middle"), g.get("notes")))
    check("browser: with nothing sticking out sideways on the way (14)", set(g.get("spill", [1])) == {0}, str(g.get("spill")))


def main():
    keep = sys.argv[sys.argv.index("--look") + 1] if "--look" in sys.argv else None
    truth, built = camera(SEED)
    for p in {p for p, _ in VIEWS}:
        place(p)                                           # made once, here, for every process to inherit
    shots = parallel(shot, [(p, truth, step(k), 900 + 10 * p + k, None) for p, k in VIEWS])
    got = parallel(looked, [(p, k, s) for (p, k), s in zip(VIEWS, shots)])
    every = lambda name: np.concatenate([g[name] for g in got])

    # 1, 2, 3
    raw = every("raw")
    check("matching in the raw pictures scatters no more than in straightened ones (1)", spread(raw[:, 0]) < 1.05 * spread(raw[:, 1]),
          "%.4f px and %.4f, %d points" % (spread(raw[:, 0]), spread(raw[:, 1]), len(raw)))
    check("and has no bias of its own, to 0.01 px (1)", abs(np.median(raw[:, 0])) < 0.01, "%+.4f px, straightened %+.4f" % tuple(np.median(raw, 0)))
    t = np.median([g["time"] for g in got], 0)
    check("a look takes under a fifth of the time (1)", t[0] < t[1] / 5,
          "%.0f ms, against %.0f to straighten, match and refine 300 points; and %.0f for each place touched" % tuple(1e3 * t))
    g = every("ground")
    check("must fail: a match on near ground said of its window's middle and not its edges (2)", spread(g[:, 1]) > 1.5 * spread(g[:, 0]),
          "%.2f px of the edges, %.2f of the middle, %d points" % (spread(g[:, 0]), spread(g[:, 1]), len(g)))
    e = every("look")
    z = np.abs(e[:, 0]) / e[:, 1]
    check("a look's points: two in three within the error stated, 19 in 20 within twice it (3)", np.mean(z < 1) > 0.68 and np.mean(z < 2) > 0.95,
          "%.0f%% and %.0f%% of %d" % (100 * np.mean(z < 1), 100 * np.mean(z < 2), len(z)))

    # 4
    taps = np.stack([g["taps"] for g in got])
    for what, part in (("anywhere", taps[:, :TAPS]), ("along the horizon", taps[:, TAPS:])):
        f = part.reshape(-1, 4)
        f, asked = f[f[:, 2] > 0], len(f)
        z = np.abs(f[:, 0]) / f[:, 1]
        wrong = (z > 5) & (np.abs(f[:, 0]) > 0.5)
        check("a finger %s: four in five are answered, 19 in 20 of those within twice the error stated (4)" % what,
              len(f) > 0.8 * asked and np.mean(z < 2) > 0.95, "%d of %d; %.0f%% within it, %.1f%% within twice" % (len(f), asked, 100 * np.mean(z < 1), 100 * np.mean(z < 2)))
        check("a finger %s: fewer than 1 in 50 are something that is not there (4)" % what, wrong.mean() < 0.02, "%d of %d" % (wrong.sum(), len(f)))
    f = taps.reshape(-1, 4)
    f = f[np.isfinite(f[:, 3])]
    there = f[:, 3] < np.maximum(2 * f[:, 1], 0.5)
    check("a finger: three in five answers are said of the very pixel, and nine in ten of those are what is at it or a pixel off (4)",
          len(f) > 0.6 * (taps[..., 2] > 0).sum() and there.mean() > 0.9, "%d of %d; %.1f%%" % (len(f), (taps[..., 2] > 0).sum(), 100 * there.mean()))
    one, read = np.abs(every("one window")), np.abs(taps[taps[:, :, 2] > 0][:, 0])
    check("must fail: believing the one window under it: half are answered, twice as many of them wrongly (4)",
          len(one) < 0.65 * taps[..., 0].size and np.mean(one > 1.0) > 1.5 * np.mean(read > 1.0),
          "%d of %d; %.1f%% over a pixel out, against %.1f%%" % (len(one), taps[..., 0].size, 100 * np.mean(one > 1.0), 100 * np.mean(read > 1.0)))
    p = np.concatenate(parallel(on_posts, POSTS))
    said, right = np.isfinite(p).mean(0), np.nanmean(p, 0)
    check("a finger on a post 6 to 25 px wide: three in four are answered, and five in six of those are the post (4)", said[0] > 0.75 and right[0] > 0.83,
          "%.0f%% of %d; %.0f%%" % (100 * said[0], len(p), 100 * right[0]))
    check("must fail: by the windows round it alone (4)", right[1] < 0.6, "%.0f%% are the post" % (100 * right[1]))

    # 5
    far = every("hills")
    check("the hills at 2 km are said to be beyond something they are beyond (5)", len(far) > 30 and np.mean((far[:, 0] < 2100) & (far[:, 1] > 500)) > 0.95,
          "%d places; beyond %.0f m typically, %.0f at most; %d of them with a range" % (len(far), np.median(far[:, 0]), far[:, 0].max(), np.isfinite(far[:, 1]).sum()))
    q = quick.Quick(truth, tasks.d_max(truth))
    look = q.look(*shots[1])
    sky = scene.true_range(place(SEED), truth, truth, *(g.ravel() for g in np.meshgrid(np.arange(60, W - 60, 40.0), np.arange(40, 200, 20.0))), step(1))
    U, V = (g.ravel()[~np.isfinite(sky)] for g in np.meshgrid(np.arange(60, W - 60, 40.0), np.arange(40, 200, 20.0)))
    gu, gv = (g.ravel() for g in np.meshgrid(np.arange(-7, 8, 1.0), np.arange(-7, 8, 1.0)))
    blue = [r for r in (q.read(look, u, v) for u, v in zip(U, V)) if r and np.abs(r.d - true_disparity(SEED, 1, truth, truth, r.u + gu, r.v + gv)).min() > 0.5]
    rng = np.random.default_rng(1)
    dark = [np.clip(rng.normal(3, 1.5, (H, W)), 0, 255).astype(np.uint8) for _ in "LR"]
    black = np.zeros_like(dark[0])
    lids = [q.look(*two) for two in (dark, (black, shots[1][1]), (shots[1][0], black), (black, black))]
    check("the sky is nothing but what stands against it, 49 times in 50, and with either lens covered there is nothing (5)",
          len(blue) < 0.02 * len(U) and all(len(l.m.u) == 0 and q.read(l, W / 2, H / 2) is None for l in lids),
          "%d of %d in the sky; %s points in the dark" % (len(blue), len(U), [len(l.m.u) for l in lids]))

    # 6: two things as far off as one another, seen by a rig whose yaw is half a pixel out
    out = quick.Quick(truth.moved(truth.c + np.eye(rigs.NC)[1] * 0.5 / truth.f), tasks.d_max(truth))
    look = out.look(*shots[0])
    m = look.m
    d = true_disparity(SEED, 0, truth, out.rig, m.u, m.v)
    far = np.where((d < truth.disparity(50.0)) & (d > truth.disparity(150.0)) & (np.abs(m.d - d) < 2))[0]
    gap, own = [], []
    P = np.stack([*out.rig.norm(m.u, m.v), np.ones(len(d))], 1) * out.rig.range(d)[:, None]
    for n, i in enumerate(far):
        for j in far[n + 1:]:
            true = np.linalg.norm(P[i] - P[j])
            if true > 5 and abs(d[i] - d[j]) < 0.3:                    # side by side, not one behind the other
                r = [quick.Reading(m.u[k], m.v[k], look.range_m[k], look.sigma_m[k], 0.0, 1, m.d[k], quick.MATCH_PX, 0.5) for k in (i, j)]
                g, s = out.between((m.u[i], m.v[i], r[0]), (m.u[j], m.v[j], r[1]))
                gap.append((g - true, s, true))
                own.append(abs(look.range_m[i] / (out.rig.range(d[i]) * np.linalg.norm([*out.rig.norm(m.u[i], m.v[i]), 1.0])) - 1) * out.rig.range(d[i]))
    gap = np.array(gap)
    check("half a pixel out, two things side by side at 50 to 150 m: their gap is five times nearer right than their range (6)",
          len(gap) > 20 and 5 * np.median(np.abs(gap[:, 0])) < np.median(own), "%.2f m of %.0f, against %.1f m; %d pairs" % (
              np.median(np.abs(gap[:, 0])), np.median(gap[:, 2]), np.median(own), len(gap)))
    check("and within twice the error stated for it (6)", np.mean(np.abs(gap[:, 0]) < 2 * gap[:, 1]) > 0.95, "%.0f%%" % (100 * np.mean(np.abs(gap[:, 0]) < 2 * gap[:, 1])))

    # 7
    said = []
    for axis, turn in ((0, 1e-3), (2, 2e-3)):                          # a nod, and a turn about its own axis
        r = truth.moved(truth.c + np.eye(rigs.NC)[axis] * turn)
        said.append(quick.Quick(r, tasks.d_max(r)).look(*shots[0]).shift_px)
    still = max(g["shift"] for g in got)
    f = truth.f / 1000                                                 # px a mrad
    check("a nod of 1 mrad and a turn of 2 are seen for what they are, and standing still is not (7)",
          abs(said[0] / f - 1) < 0.1 and abs(said[1] / f - 2) < 0.2 and still < 0.05, "%.2f mrad and %.2f, against %.3f px at rest" % (said[0] / f, said[1] / f, still))
    D = np.array(parallel(drifted, [(VIEWS[0], s, shots[0]) for s in range(24)]))
    check("after moving as drift.py says it may, however far, it finds its points and sees what there is to see (7)",
          D[:, 0].min() > 0.5 * len(got[0]["look"]) and np.all(np.abs(D[:, 1] - D[:, 2]) < quick.CALIBRATION_FLOOR_PX),
          "%d points at the least and %d typically, against %d unmoved; %.1f px typically and up to %.1f, never more than %.2f from a perfect look at them" % (
              D[:, 0].min(), np.median(D[:, 0]), len(got[0]["look"]), np.median(D[:, 1]), D[:, 1].max(), np.abs(D[:, 1] - D[:, 2]).max()))
    rng = np.random.default_rng(0)
    e, s = np.array([by_geometry(truth, drift.drifted(truth, drift.Drift(), rng)) for _ in range(600)]).T
    s = np.hypot(s, quick.CALIBRATION_FLOOR_PX)
    check("and what is stated for it is 1 sigma of what cannot be seen, near enough (7)", 0.6 < np.mean(e < s) < 0.75 and np.mean(e < 2 * s) > 0.83,
          "%.0f%% of %d such movements within one, %.0f%% within two" % (100 * np.mean(e < s), len(e), 100 * np.mean(e < 2 * s)))

    # 8
    looks = [q.look(*s) for s in shots[:5]]
    A = truth.rectification()
    m = looks[0].m
    d = true_disparity(SEED, 0, truth, truth, m.u, m.v)
    pick = np.where((np.abs(m.d - d) < 0.5) & (d < truth.disparity(12.0)) & (np.abs(m.u - W / 2) < W / 4) & (np.abs(m.v - H / 2) < H / 4))[0][::4]
    M0 = step(0)
    miss, lost = [], 0
    for i in pick:
        X = (np.array([*truth.norm(m.u[i], m.v[i]), 1.0]) * truth.range(d[i])) @ A @ M0.R + M0.C
        pin = live.Pin("A", looks[0], (m.u[i], m.v[i]), looks[0], (m.u[i], m.v[i]), 0.0, None, 0.0)
        for k, look in enumerate(looks[1:], 1):
            pin.follow(q, look, float(k))
        M = step(4)
        x = A @ (M.R @ (X - M.C))
        if pin.look is looks[4]:
            miss.append(np.hypot(*(np.array(truth.pix(x[0] / x[2], x[1] / x[2])) - pin.at)))
        else:
            lost += 1
    check("four steps on, what was tapped is still what is followed, to a finger's breadth (8)", len(miss) > 0.7 * len(pick) and np.percentile(miss, 90) < 8.0,
          "%d of %d; %.1f px off typically, %.1f at worst" % (len(miss), len(pick), np.median(miss), np.max(miss)))

    # 9 to 12
    tmp = tempfile.mkdtemp(prefix="stereo_live_")
    at = lambda n: os.path.join(tmp, n)
    for k in range(5):
        pairs.save(at("walk"), k, *shots[k])
    rigs.write(truth, at("truth.json"))
    rigs.write(built, at("built.json"))
    ps = pairs.load(at("walk"))
    drawn = drawing(at)
    the_server(ps, at, truth)
    a_program(ps, at)
    a_robot(ps, at)
    the_walk(ps, at, truth)
    the_cameras(at)
    rng = np.random.default_rng(SEED)
    poses = [p for _ in range(2) for p in held_up(built, rng, corners(BOW))[1]]                      # the second lot in case it wants more
    views = [(p[0], v) for p, v in zip(poses, parallel(sheet_shot, [(built, *p, BOW, 500 + k, None) for k, p in enumerate(poses)]))]
    from_nothing(ps, at, truth, built, views)
    the_example(at, drawn)
    the_page(ps, at, views, keep)
    shutil.rmtree(tmp)
    return check.done()


if __name__ == "__main__":
    sys.exit(main())
