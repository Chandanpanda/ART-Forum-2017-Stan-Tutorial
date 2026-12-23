"""The picture with ranges on it, on a phone.

    python3 -m stereo.field live                       # on the Pi; the calibration is rig.json, or --rig
    python3 -m stereo.field live --from walk1          # on anything, as a rehearsal

NOT YET RUN ON HARDWARE, any more than capture.py, where its pictures come
from.  Played from a folder it is tested, the page included (check_live), and
once with the Pi's camera software under it (pretend/rehearse.py).

One thread takes a pair, looks at it (quick.py) and puts it up.  Each browser
asks for the next one after the one it has, and says which part of the view it
is showing: that part is cut out of the full-size picture for it.  A person
100 m off is 7 pixels wide, and a phone that shows the whole view gives them
two.

A PAIR NOBODY HAS CALIBRATED starts at the board: the page asks for its
measures, leads through holding it up (guide.py), and goes on to the ranges.

A FINGER LANDS ON WHAT IS ON THE SCREEN, and by then the camera has seen
more.  So the last few looks are kept, a touch is read on the one that was
touched, and what was touched is followed from look to look after that.

WALKING FIVE STEPS IS A BUTTON.  The pairs go into a folder, the same `walk`
anyone can type works them out beside the live picture, and its verdict
decides whether the new calibration is taken up.

IT LOOKS ONLY WHILE SOMEONE IS LOOKING.  Work is heat, and heat is what moves
the calibration.  What it saw before a rest is not given out as what it sees.

A PROGRAM MAY ASK AS WELL: for all that was measured in a look, for its
picture, and for what is at a pixel of that picture.  stereo_camera.py is the
other end of this, one file to copy.  It is told how old everything is and not
only when it was, because a Pi in a field may not know what time it is; and why
it gets nothing, in words.

THE PHONE MAY BE THE ONLY SCREEN THERE IS.  So the page is there before the
cameras are, and what is wrong with them is said on it.
"""
import base64
import collections
import itertools
import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit

import cv2
import numpy as np

from .. import match, rig as rigs
from ..bundle import CALIBRATION_FLOOR_PX
from ..match import MATCH_PX
from ..quick import Look, Quick, Reading, metres
from . import board, guide, pairs, tasks
from .bench import Mismeasured
from .guide import Guide

HERE = os.path.dirname(os.path.abspath(__file__))
ACROSS = 820              # px, the picture sent: what a phone shows of it
KEPT = 8                  # looks: a touch is on one that is a few old
PINS = 6                  # things followed at once; the oldest makes room
LOST_S = 10.0             # s out of sight before a pin is given up
IDLE_S = 5.0              # s after the last browser asked, the cameras rest
STEPS, STEP_S = 6, 0.8    # the walk: pairs, and s between them, which is a person's pace
PAGE, CLIENTS = "live.html", ("stereo_camera.py", "stereo_camera_ros.py")        # and what a program copies to ask by


class Folder:
    """Pairs taken before, in place of the cameras: played forward and then
    back, so that what is followed stays in view."""

    def __init__(self, ps, every_s=0.5):
        self.ps, self.every_s, self.k, self.due, self.swapped = ps, every_s, 0, 0.0, False

    def rewind(self):
        self.k = 0

    def swap(self):
        self.swapped = not self.swapped

    def pair(self):
        time.sleep(max(0.0, self.due - time.monotonic()))
        self.due = time.monotonic() + self.every_s
        n = len(self.ps)
        k = self.k % max(2 * n - 2, 1)
        self.k += 1
        p = self.ps[min(k, 2 * n - 2 - k)]
        return (*p.read()[::-1 if self.swapped else 1], dict(p.meta, t=time.time()))              # as if they were taken now

    def close(self):
        pass


@dataclass
class Pin:
    """Something a finger was put on."""
    name:    str
    first:   Look                   # where it was put, and where that is in that look, full-size straightened pixels
    first_at: tuple
    look:    Look                   # where it was last seen
    at:      tuple
    seen:    float                  # when
    reading: Reading
    read:    float                  # when

    def follow(self, quick, look, now):
        """Find it in the next look.  Look to look the errors add up and it
        would creep away; so it is found from the last one and then compared
        with the first, for as long as that still looks the same."""
        p = quick.carry(self.look, look, [self.at])
        if not np.isfinite(p).all():
            return
        q = quick.carry(self.first, look, [self.first_at], p)
        if np.isfinite(q).all():
            p = q
        else:
            self.first, self.first_at = self.look, self.at
        self.look, self.at, self.seen = look, tuple(float(x) for x in p[0]), now
        r = quick.read(look, *self.at)
        if r is not None:
            self.reading, self.read = r, now


@dataclass
class Shown:
    """One look, as it was put up."""
    id:    int
    quick: Quick
    look:  Look
    pins:  list                     # (name, where it is in this look or None, Reading, whether that was read in this look)
    taken: float                    # when its pictures were, by time.monotonic()


@dataclass
class Held:
    """One look while the board is held up."""
    id:    int
    size:  tuple                    # px, of the picture or of the two side by side
    jpg:   bytes
    bench: dict                     # what the page is to say


class Live:
    """The cameras (or a folder), the calibration, what has been seen lately
    and what is being followed.  `run` goes round in a thread of its own;
    everything else is asked by the browsers' threads."""

    def __init__(self, rig_path, source, out=None, nearest=tasks.NEAREST, steps=STEPS, step_s=STEP_S, print=lambda s: None):
        """source: Cameras or a Folder, or what gives one when it is called,
        which is then tried until it does; print: where trouble is told too."""
        self.rig_path, self.out = os.path.abspath(rig_path), os.path.abspath(out or rig_path)
        self.source, self.nearest, self.steps, self.step_s, self.print = source, nearest, steps, step_s, print
        self.quick, self.trouble, self.stopped = None, "", False
        self.kept, self.ids = collections.deque(maxlen=KEPT), itertools.count(1)
        self.given = collections.deque(maxlen=KEPT)           # those a program has the picture of: it may be a while before it asks about it
        self.pins, self.names = [], (chr(65 + k % 26) for k in itertools.count())
        self.when = collections.deque(maxlen=10)              # when the last looks went up
        self.walk = dict(state="none")
        self.bench, self.guide, self.apart = None if os.path.exists(rig_path) else dict(state="ask"), None, None
        self.shown = None                                     # a guide that has all its pictures and was given measures that cannot be right
        self.new = threading.Condition()                      # held to change any of the above
        self.asked = time.monotonic()

    # ------------------------------------------------------- the one that looks
    def run(self):
        while not self.stopped:
            with self.new:
                self.new.wait_for(lambda: self.stopped or self.walking() or time.monotonic() - self.asked < IDLE_S)
                if self.walk["state"] == "asked":
                    self.walk, self.walk_due = dict(state="walking", taken=0, of=self.steps), time.monotonic()
                    getattr(self.source, "rewind", lambda: None)()
            try:
                if callable(self.source):
                    self.source = self.source()
                L, R, meta = self.source.pair()
                taken = time.monotonic() - (time.time() - meta["t"])
                if self.bench:
                    self.hold_up(L, R, meta)
                else:
                    self.see(L, R, taken)
                    self.step(L, R, meta)
                self.trouble = ""
            except Exception as e:                    # whatever it was, the next pair may well be all right
                if str(e) != self.trouble:
                    self.trouble = in_words(e)
                    self.print(self.trouble)
                time.sleep(1.0)
            with self.new:
                self.new.notify_all()

    def see(self, L, R, taken):
        quick = self.quick
        if quick is None:
            rig = tasks.like(rigs.read(self.rig_path), L)
            quick = self.quick = Quick(rig, tasks.d_max(rig, self.nearest))
        look, now = quick.look(L, R), time.monotonic()
        for p in list(self.pins):
            p.follow(quick, look, now)
        with self.new:
            self.pins = [p for p in self.pins if now - p.seen < LOST_S]
            self.kept.append(Shown(next(self.ids), quick, look, [(p.name, p.at if p.look is look else None, p.reading, p.read == now)
                                                                 for p in self.pins], taken))
            self.when.append(now)

    # --------------------------------------------------------------- the board
    def hold_up(self, L, R, meta):
        """One look while the board is asked for, and the calibration when it
        has been shown all round."""
        g, tell, found, now = self.guide, dict(self.bench or {}), {}, time.monotonic()
        stage = g and g.stage or "both"
        if g and g.stage:
            found = g.look(L, R, meta, now)
            if g.word == "swapped":
                self.source.swap()
                return
        ims = [im for s, im in (("L", L), ("R", R)) if stage in ("both", s)]
        H, W = L.shape
        k = max(1, W // ACROSS)
        jpg = cv2.imencode(".jpg", np.hstack([match.shrink(im, k) for im in ims]), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        if g:
            across, down = g.board
            edge = [0, across - 1, across * down - 1, across * (down - 1)]
            left = g.todo.get(g.stage, set())
            tell.update(stage=g.stage, asked=stage, kept=g.kept, word=g.word, why=g.why, grid=(guide.ACROSS, guide.DOWN),
                        parts=[q for q in left if isinstance(q, tuple)], leans=[q for q in guide.LEANS if q in left],
                        found=[(c[edge] + 0.5 + [W * i, 0]).tolist() for i, c in enumerate(found.values()) if c is not None])
        with self.new:
            self.kept.append(Held(next(self.ids), (W * len(ims), H), jpg, tell))
            self.when.append(now)
        if g and not g.stage:
            try:
                rigs.write(g.rig(self.apart), self.out)
            except Exception as e:                    # its pictures are kept, for `bench` to be tried on; here it starts over, unless
                self.bench, self.guide = dict(state="ask", why=in_words(e)), None                 # it was only the rule that was misread
                self.shown = g if isinstance(e, Mismeasured) else None
                return
            with self.new:
                self.rig_path, self.quick, self.guide, self.bench, self.walk, self.pins = self.out, None, None, None, dict(state="none"), []

    def start_bench(self, square=None, apart=None):
        """square, apart: mm, off a rule.  Without them it asks; words come
        back when they cannot be right."""
        if square is None:
            self.guide, self.shown, self.bench = None, None, dict(state="ask")
            return ""
        if not 5 <= square <= 500:
            return "A square of %g mm?  It is 33 mm on A3." % square
        if apart is not None and not 20 <= apart <= 5000:
            return "The lenses %g mm apart?  Measure from the middle of one to the middle of the other." % apart
        self.apart = apart and apart / 1e3
        g = self.shown or Guide(os.path.join(os.path.dirname(self.out), "boards", time.strftime("%Y%m%d-%H%M%S")), square / 1e3)
        g.measured(square / 1e3)
        self.bench = dict(state="showing")
        self.guide, self.shown = g, None
        return ""

    def leave_bench(self):
        """Back to the ranges, if there is a calibration to have them by."""
        if os.path.exists(self.rig_path):
            self.guide = self.shown = self.bench = None

    # ------------------------------------------------------- the ones that ask
    def newer(self, after, wait_s=10.0):
        """The latest look, once there is one after `after`; None if none
        comes."""
        with self.new:
            last = self.kept[-1].id if self.kept else 0
            if after > last:                                  # it has the number from before this was switched off and on
                after = 0
            if time.monotonic() - self.asked > IDLE_S:        # it was resting: what it saw was then, and so was what went wrong
                after, self.trouble = last, ""
            self.asked = time.monotonic()
            self.new.notify_all()
            self.new.wait_for(lambda: self.kept and self.kept[-1].id > after or self.trouble, wait_s)
            return self.kept[-1] if self.kept and self.kept[-1].id > after else None

    def state(self):
        rate = (len(self.when) - 1) / (self.when[-1] - self.when[0]) if len(self.when) > 1 else None
        return dict(trouble=self.trouble, walk=self.walk, rate=rate)

    def doubts(self, shown):
        W, H = shown.quick.rig.size
        return dict(moved=bool(shown.look.shift_px > CALIBRATION_FLOOR_PX),
                    rough=bool(shown.quick.calibration_px(W / 2, H / 2, 0.0)[0] > 2 * CALIBRATION_FLOOR_PX))        # it has not been walked with yet

    def tell(self, shown, u=None, v=None, w=None):
        """All a browser needs to show the part of a look w pixels wide round
        (u, v)."""
        if isinstance(shown, Held):
            return dict(id=shown.id, size=shown.size, jpg=base64.b64encode(shown.jpg).decode(), bench=dict(
                shown.bench, back=os.path.exists(self.rig_path), square=board.drawing()[1]), **self.state())
        q, k = shown.quick, shown.look
        W, H = q.rig.size
        im, view = q.cut(k, *(b if a is None else a for a, b in ((u, W / 2), (v, H / 2), (w, W))), ACROSS)
        r = q.read(k, view[0], view[1])
        pins, last = [], None
        for name, at, reading, fresh in shown.pins:
            pins.append(dict(say(reading), name=name, at=at, fresh=fresh))     # at: where the finger was, not what was read by
            gap = last and last[1] and at and q.between((*last[1], last[2]), (*at, reading))
            if gap:                                           # both are in the picture: how far from the one to the other
                pins[-1]["gap"] = dict(to=last[0], m=gap[0], s=gap[1])
            last = name, at, reading
        px = float(np.hypot(MATCH_PX, q.calibration_px(W / 2, H / 2, k.shift_px)[0]))      # of one match, in the middle
        return dict(id=shown.id, size=(W, H), view=view, middle=r and say(r), pins=pins,
                    dots=[[round(float(x), 1) for x in p] for p in zip(k.m.u, k.m.v, k.range_m)],
                    hundred=metres(q.rig, W / 2, H / 2, q.rig.disparity(100.0), px)[1],
                    scale=(float(q.rig.range(q.d_max)), float(q.rig.range(10 * px))),      # from the nearest to where a tenth is wrong
                    jpg=base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode(), **self.doubts(shown), **self.state())

    def touch(self, id, u, v):
        """Read what is at (u, v) of that look, and follow it from then on."""
        with self.new:
            shown = next((s for s in self.kept if s.id == id), self.kept[-1] if self.kept else None)
        r = isinstance(shown, Shown) and shown.quick.read(shown.look, u, v)
        if not r:
            return None
        now = time.monotonic()
        with self.new:
            pin = Pin(next(self.names), shown.look, (u, v), shown.look, (u, v), now, r, now)
            self.pins = self.pins[1 - PINS:] + [pin]
            shown.pins = shown.pins[1 - PINS:] + [(pin.name, pin.at, r, True)]
        return dict(say(r), name=pin.name, u=u, v=v)

    def forget(self, name):
        with self.new:
            self.pins = [p for p in self.pins if p.name != name]
            for s in self.kept:
                if isinstance(s, Shown):
                    s.pins = [p for p in s.pins if p[0] != name]

    # ----------------------------------------------------- a program that asks
    def meant(self, id=None, after=0.0):
        """The look a program asks about: the one it names, or the latest."""
        if id is None:
            shown = self.newer(after)
            if not shown:
                raise NoAnswer(503, self.trouble or "no picture yet: the cameras may still be starting")
        else:
            with self.new:
                shown = next((k for k in [*self.kept, *self.given] if k.id == id), None)
            if not shown:
                raise NoAnswer(404, "look %d is not kept any more.  One whose picture was asked for is kept longer" % id)
        if isinstance(shown, Held):
            raise NoAnswer(503, "it is not calibrated yet: open its page on a phone, which leads through that")
        return shown

    def tell_program(self, what, u=None, v=None, **which):
        """(what it asked for, of which kind that is)."""
        shown = self.meant(**which)
        q, k = shown.quick, shown.look
        W, H = q.rig.size
        if what == "/picture.jpg":
            with self.new:
                if all(k is not shown for k in self.given):
                    self.given.append(shown)
            return cv2.imencode(".jpg", q.cut(k, W / 2, H / 2, W, W)[0], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(), "image/jpeg"
        age = time.monotonic() - shown.taken
        told = dict(id=shown.id, t=round(time.time() - age, 3), age=round(age, 3))
        if what == "/range":
            r = q.read(k, W / 2 if u is None else u, H / 2 if v is None else v)
            told["point"] = r and point(q.rig, r.u, r.v, r.d, r.range_m, r.sigma_m, r.least_m)
        else:
            told.update(size=(W, H), f=q.rig.f, points=[point(q.rig, *p) for p in zip(
                k.m.u, k.m.v, k.m.d, k.range_m, k.sigma_m, k.range_m / (1 + 2 * k.sigma_m / k.range_m))],
                        **self.doubts(shown), **self.state())
        return told, "application/json"

    # ---------------------------------------------------------------- the walk
    def walking(self):
        return self.walk["state"] in ("asked", "walking")

    def start_walk(self):
        with self.new:
            if self.walking() or self.walk["state"] == "working":
                return
            self.walk = dict(state="asked", taken=0, of=self.steps)
            self.walk_to = os.path.join(os.path.dirname(self.out), "walks", time.strftime("%Y%m%d-%H%M%S"))
            self.new.notify_all()

    def step(self, L, R, meta):
        """Keep this pair if the walk is due one."""
        if self.walk["state"] != "walking" or time.monotonic() < self.walk_due:
            return
        self.walk_due = time.monotonic() + self.step_s
        k = self.walk["taken"]
        pairs.save(self.walk_to, k, L, R, meta)
        self.walk = dict(self.walk, taken=k + 1)
        if k + 1 == self.steps:
            self.walk = dict(state="working")
            threading.Thread(target=self.work_out, daemon=True).start()

    def work_out(self):
        """In a process of its own: it is minutes of arithmetic on a small
        computer, and the picture goes on beside it."""
        p = subprocess.run([sys.executable, "-m", "stereo.field", "walk", self.walk_to, "--rig", self.rig_path, "--out", self.out,
                            "--nearest", str(self.nearest)], cwd=os.path.join(HERE, "..", ".."), capture_output=True, text=True)
        said = [l.partition(": ")[2] for l in p.stdout.splitlines() if l.startswith(("GOOD: ", "DO NOT USE IT: "))]
        why = said[-1] if said else (p.stderr.strip().splitlines() or ["it stopped without a word"])[-1]
        with self.new:
            if p.returncode == 0:
                self.rig_path, self.quick = self.out, None         # the next look is with the new one
            self.walk = dict(state="good" if p.returncode == 0 else "refused", why=why)

    def stop(self):
        with self.new:
            self.stopped = True
            self.new.notify_all()


def in_words(e):
    """These are said in words by whoever raised them; of the others, how it
    came about goes to the terminal."""
    if not isinstance(e, (RuntimeError, ValueError, OSError)):
        traceback.print_exc()
    return str(e)


def point(rig, u, v, d, range_m, sigma_m, least_m):
    """Something that was measured, for a program: px in the picture; and m,
    x to the right of the left lens, y down and z forward.  Without those it is
    only known to be beyond least_m."""
    out = dict(u=u, v=v, beyond=least_m)
    if np.isfinite(range_m):
        x, y = rig.norm(u, v)
        z = rig.range(d)
        out.update(x=x * z, y=y * z, z=z, range=range_m, error=sigma_m)
    return {k: round(float(q), 3) for k, q in out.items()}


def say(r):
    """A Reading for a browser; without m it is only known to be beyond `least`."""
    return dict(at=(r.u, r.v), least=r.least_m, **(dict(m=r.range_m, s=r.sigma_m) if np.isfinite(r.range_m) else {}))


class NoAnswer(Exception):
    """Why a program gets none: (the HTTP status, in words)."""


class Browser(BaseHTTPRequestHandler):
    """What a browser may ask, and a program.  `live` is put in by `server`."""
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True                        # an answer is two writes; the second is not to wait for the first's receipt
    live, files = None, {}

    def answer(self, body, kind="application/json", status=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        at = urlsplit(self.path)
        if at.path == "/":
            return self.answer(self.files[PAGE], "text/html; charset=utf-8")
        if at.path == "/board.pdf":
            return self.answer(board.pdf(), "application/pdf")
        if at.path[1:] in CLIENTS:
            return self.answer(self.files[at.path[1:]], "text/x-python")
        if at.path in ("/ranges", "/range", "/picture.jpg"):
            may = dict(id=int, after=int, **(dict(u=float, v=float) if at.path == "/range" else {}))
            try:
                q = {k: may[k](x) for k, x in parse_qsl(at.query, keep_blank_values=True)}
            except (KeyError, ValueError):
                return self.answer(dict(trouble="cannot make out  %s" % at.query), status=400)
            try:
                return self.answer(*self.live.tell_program(at.path, **q))
            except NoAnswer as e:
                return self.answer(dict(trouble=e.args[1]), status=e.args[0])
        if at.path != "/look":
            return self.answer({}, status=404)
        q = {k: float(x) for k, x in parse_qsl(at.query)}
        shown = self.live.newer(q.pop("after", 0.0))
        self.answer(self.live.tell(shown, **q) if shown else self.live.state())

    def do_POST(self):
        a = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        do = {"/pin": lambda: self.live.touch(int(a["id"]), float(a["u"]), float(a["v"])), "/unpin": lambda: self.live.forget(a["name"]),
              "/walk": self.live.start_walk, "/bench": lambda: self.live.leave_bench() if a.get("leave") else self.live.start_bench(
                  *(a.get(k) if a.get(k) is None else float(a[k]) for k in ("square", "apart")))}.get(self.path)
        self.answer(dict(done=do()) if do else {}, status=200 if do else 404)

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionError, TimeoutError):               # the browser went away in the middle
            self.close_connection = True

    def log_message(self, *a):
        pass


def server(live, port, host=""):
    """The web server over a Live, not yet running."""
    files = {}
    for name in (PAGE, *CLIENTS):
        with open(os.path.join(HERE, name), "rb") as f:
            files[name] = f.read()
    ThreadingHTTPServer.daemon_threads = True
    return ThreadingHTTPServer((host, port), type("ThisBrowser", (Browser,), dict(live=live, files=files)))


def addresses(port):
    """Where a phone on the same network finds this computer."""
    out = ["http://%s.local:%d" % (socket.gethostname().split(".")[0], port)]
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))                  # sends nothing: it only asks which way out there is
            out.insert(0, "http://%s:%d" % (s.getsockname()[0], port))
        except OSError:
            pass
    return out


def serve(rig_path, folder, out, nearest, shrink, port, which, print=print):
    rig = rigs.read(rig_path) if os.path.exists(rig_path) else None
    if folder:
        ps = pairs.load(folder, shrink or 1)
        live = Live(rig_path, Folder(ps), out, nearest, min(len(ps), STEPS), 0.0)
    else:
        from .capture import Cameras
        if rig:
            shrink = shrink or 1
            size = rig.size[0] // shrink, rig.size[1] // shrink
        else:                                                 # read out in twos, unless told: all that small lenses resolve
            size = None
            shrink = shrink or 2
        live = Live(rig_path, lambda: Cameras(*(which or (rig.cameras if rig else (0, 1))), size=size, shrink=shrink, hold=False), out, nearest, print=print)
    try:
        web = server(live, port)
    except OSError as e:
        raise RuntimeError("port %d: %s.  Is this running already?  Where it starts with the Pi,  sudo systemctl stop camera  stops it" % (port, e.strerror))
    looking = threading.Thread(target=live.run, daemon=True)
    print("On a phone on the same Wi-Fi, open  %s\nAnyone on that Wi-Fi can.  Ctrl-C stops it." % "  or  ".join(addresses(port)))
    if rig is None:
        print("There is no calibration in %s yet, so it begins with that: have a chessboard printed (python3 -m stereo.field board board.pdf)" % rig_path)
    looking.start()
    try:
        web.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        live.stop()
        looking.join(5.0)
        if not callable(live.source):
            live.source.close()
        web.server_close()
