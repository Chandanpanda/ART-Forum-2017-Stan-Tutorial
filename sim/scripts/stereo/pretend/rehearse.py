"""capture.py and live.py on the Raspberry Pi's own camera software, over two
cameras that are not there (pretend.cpp) and that go wrong as cameras do.

    sim/scripts/stereo/pretend/build.sh LIBCAMERA                  # its source, 0.7.0; ten minutes, once
    export PYTHONPATH=LIBCAMERA/build/src/py:PICAMERA2             # and Picamera2's, 0.3.39, with what its setup.cfg asks for
    python3 sim/scripts/stereo/pretend/rehearse.py [-v] [--look DIR]

Linux, and as root: every part gets a network of its own, which is how to be
in a field without Wi-Fi.  Two minutes on four cores.

What the pretend cameras do was read in libcamera's source, not seen on a Pi.
So this finds what cannot work there.  It does not say that the rest will.

--look DIR keeps the phone's screens.
"""
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import numpy as np

from common import Report
from stereo.field import capture

SIM = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SIZE = 1640, 1232
ROUTE = re.search(r"sudo (ip route .*?)  ", capture.NOWHERE)[1]                      # what it says to type
OWN = "ip link add wlan0 type veth peer name air && ip link set air up && ip addr add 10.42.0.1/24 dev wlan0 && ip link set wlan0 up"


class Told:
    """What the cameras are told, in the files they look at."""

    def __init__(self, at):
        self.at = at

    def __call__(self, name, what=b""):
        with open(os.path.join(self.at, "new"), "wb") as f:
            f.write(what if isinstance(what, bytes) else str(what).encode())
        os.rename(os.path.join(self.at, "new"), os.path.join(self.at, name))         # never half of it

    def no_more(self, name):
        os.remove(os.path.join(self.at, name))


def begin(**kw):
    """(the cameras, or what was said instead; how long that took, s)"""
    t0 = time.monotonic()
    try:
        cams = capture.Cameras(**dict(dict(size=SIZE, hold=False), **kw))
    except RuntimeError as e:
        cams = str(e)
    return cams, time.monotonic() - t0


def go_on(cams, seconds):
    """Pair after pair: ([(s it took, us apart, right one's light over the
    left one's)], [(s it took, what was said instead)])."""
    got, said, until = [], [], time.monotonic() + seconds
    while time.monotonic() < until:
        t0 = time.monotonic()
        try:
            L, R, meta = cams.pair()
            got.append((time.monotonic() - t0, abs(meta["apart_us"])))
        except RuntimeError as e:
            said.append((time.monotonic() - t0, str(e)))
            time.sleep(1.0)                                    # as live.py does
    return got, said


# ================================================================ THE PARTS
# each in a process and a network of its own; they yield (what, whether it is so, what it was)
def nowhere(tell):
    said, took = begin()
    yield "with no network it says what to type, and at once", said == capture.NOWHERE and took < 2, "%s, after %.1f s" % (said, took)


def own_wifi(tell):
    said, took = begin()
    yield "with none but the Wi-Fi it makes itself too", said == capture.NOWHERE and took < 2, "%s, after %.1f s" % (said, took)


def steady(tell):
    cams, took = begin()
    got, said = go_on(cams, 4)
    yield "with that typed they are in step within 5 s, ten pairs a second", took < 5 and len(got) > 36 and not said and max(a for _, a in got) < 50, (
        "%.1f s; %d pairs in 4 s, at most %.0f us apart; %s" % (took, len(got), max(a for _, a in got), said))
    tell("ppm0", 50)
    tell("ppm1", -50)
    got, said = go_on(cams, 20)
    cams.close()
    yield "with clocks 100 ppm apart no pair is further apart than it may be, and none is refused", (
        not said and max(a for _, a in got) < 1e6 * capture.TOGETHER_S and max(t for t, _ in got) < capture.WORD_S), (
        "%d pairs in 20 s, %.0f us apart typically and %.0f at most, waited for %.1f s at most; %s" % (
            len(got), np.median([a for _, a in got]), max(a for _, a in got), max(t for t, _ in got), said))


def neighbours(tell):
    """Two of them on one Wi-Fi."""
    names = {}
    for keep in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            script = "\n".join(["ip link set lo up", "ip link add wa type veth peer name wb", "unshare -n sleep 30 & other=$!", "sleep 0.3",
                                "ip link set wb netns $other", "ip addr add 192.168.7.1/24 dev wa; ip link set wa up; ip route add default via 192.168.7.2",
                                "nsenter -t $other -n sh -c 'ip link set lo up; ip addr add 192.168.7.2/24 dev wb; ip link set wb up; ip route add default via 192.168.7.1'",
                                "%s; nsenter -t $other -n %s" % (ROUTE, ROUTE) if keep else "", "mkdir %s/a %s/b" % (tmp, tmp),
                                'PRETEND=%s/a "$0" "$1" --part neighbour & a=$!' % tmp, "sleep 0.7", 'PRETEND=%s/b nsenter -t $other -n "$0" "$1" --part neighbour & b=$!' % tmp,
                                "wait $a $b; kill $other"])
            p = subprocess.run(["unshare", "-n", "sh", "-c", script, sys.executable, os.path.abspath(__file__)], capture_output=True, text=True, timeout=100)
        names[keep] = [json.loads(l)[2] for l in p.stdout.splitlines() if l.startswith("[")] or p.stderr[-500:]
    yield "a second one on the same Wi-Fi does not disturb it, with that typed", len(names[True]) == 2 and min(names[True]) > 140, "%s pairs in 15 s; without it %s" % (
        names[True], names[False])


def neighbour(tell):
    cams, _ = begin()
    got, said = go_on(cams, 15)
    cams.close()
    yield "", True, len(got)


def loose(which, words):
    def part(tell):
        cams, _ = begin()
        go_on(cams, 2)
        for k in which:
            tell("stuck%d" % k)
        _, said = go_on(cams, 8)
        for k in which:
            tell.no_more("stuck%d" % k)
        t0 = time.monotonic()
        got, after = go_on(cams, 8)
        cams.close()
        yield "%s cable loose: said within 7 s, again every time it is tried, and pictures again 4 s after it is back" % words[0], (
            {s.startswith("nothing comes from " + words[1]) for _, s in said} == {True} and said[0][0] < 7 and len(said) > 1 and not after and len(got) > 40
            and got[0][0] < 4), "%s; then %d pairs, the first after %.1f s; %s" % (said, len(got), got[0][0] if got else np.nan, after)
    return part


def blink(tell):
    cams, _ = begin()
    tell("stuck1")
    time.sleep(0.6)
    tell.no_more("stuck1")
    got, said = go_on(cams, 5)
    cams.close()
    yield "six pictures missing are only missed", len(got) > 40 and not said, "%d pairs in 5 s; %s" % (len(got), said)


def missing(tell):
    tell("gone1")
    said, _ = begin()
    yield "one that is not there when it starts is said to be missing", str(said).startswith("1 of the two cameras found"), said


def in_use(tell):
    cams, _ = begin()
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--part", "other"], capture_output=True, text=True)
    got, said = go_on(cams, 2)
    cams.close()
    other = json.loads(p.stdout.splitlines()[-1])[2]
    yield "started twice, the second says that the first has them, which goes on", "Device or resource busy" in other and len(got) > 15 and not said, other


def other(tell):
    yield "", True, begin()[0]


def module3(tell):
    tell("model", "imx708")
    cams, _ = begin(size=None, shrink=2)
    m, = cams.arrived([cams.cams[0].capture_metadata(wait=False)])
    got, said = go_on(cams, 2)
    cams.close()
    yield "Camera Module 3 is set to far away, and read out in twos", m["LensPosition"] == 0 and cams.size == (2304, 1296) and len(got) > 15 and not said, "%s, %s" % (
        cams.size, m["LensPosition"])


def light(tell):
    cams, _ = begin()
    off = []
    for how in (0.3, 1.5):
        tell("light", how)
        go_on(cams, 4)
        m = cams.arrived([c.capture_metadata(wait=False) for c in cams.cams])
        off.append([x["ExposureTime"] * x["AnalogueGain"] for x in m])
        cams.swap()                                            # so the other one has to find it now
    cams.close()
    yield "darker and lighter, the left one finds the exposure and the right one has the same, swapped too", (
        all(abs(l / r - 1) < 0.02 for l, r in off) and off[0][0] > 2 * off[1][0]), "left and right %s" % [["%.0f" % x for x in two] for two in off]


def wifi_goes(tell):
    tell("ppm0", 50)
    tell("ppm1", -50)
    cams, _ = begin()
    subprocess.run(ROUTE.replace("add", "del"), shell=True, check=True)
    _, said = go_on(cams, 12)
    subprocess.run(ROUTE, shell=True, check=True)
    got, after = go_on(cams, 8)
    cams.close()
    yield "a network that goes away while it runs is said to have, and it goes on when it is back", (
        {s for _, s in said} == {capture.NOWHERE} and len(got) > 20 and not after), "%s; then %d pairs, %s" % (said[:1], len(got), after)


def again(tell):
    cams, _ = begin(settle_s=0.0)
    held = []
    for k in range(10):
        go_on(cams, 0.3)
        capture.STUCK_S, was = 0.3, capture.STUCK_S
        tell("stuck%d" % (k % 2))
        while cams.cams:
            go_on(cams, 0.1)
        capture.STUCK_S = was
        tell.no_more("stuck%d" % (k % 2))
        gc.collect()
        held.append((len(os.listdir("/proc/self/fd")), int(open("/proc/self/statm").read().split()[1]) * 4 // 1024))
    cams.close()
    yield "given up and begun again ten times, nothing is left behind", held[-1][0] <= held[1][0] and held[-1][1] < held[1][1] + 5, "files open and MB, each time: %s" % held


def afternoon(tell):
    """Everything, through the page: the board, held up by someone, then
    walking; the camera on connector 0 is the right one."""
    from check_live import BOW, SEED, camera, corners, held_up, parallel, place, rigs, scene, sheet_shot, shot, step
    from stereo.field.stereo_camera import Camera, Trouble
    look = os.environ.get("LOOK", "-")
    truth, built = camera(SEED)
    place(SEED)
    outside = parallel(shot, [(SEED, truth, step(k), 900 + k, None) for k in range(5)])
    rng = np.random.default_rng(SEED)
    poses = [p for _ in range(2) for p in held_up(built, rng, corners(BOW))[1]]
    views = [(p[0], v) for p, v in zip(poses, parallel(sheet_shot, [(built, *p, BOW, 500 + k, None) for k, p in enumerate(poses)]))]
    url, home = "http://127.0.0.1:8000/", tempfile.mkdtemp(prefix="stereo_pi_")

    def show(two):
        for k, im in zip("10", two):
            tell(k + ".y", im.tobytes())

    def ask(what="look?after=0", **body):
        q = urllib.request.Request(url + what, json.dumps(body).encode() if body or "?" not in what else None)
        with urllib.request.urlopen(q, timeout=30) as r:
            return json.loads(r.read())

    def someone():
        """Sees what the page says, and does it a moment later."""
        left, now, stage, looks, wait, kept, after = list(range(len(views))), None, None, 0, 0, 0, 0
        while not done.is_set():
            try:
                s = ask("look?after=%d" % after)
            except OSError:
                time.sleep(0.2)
                continue
            after, b, w = s.get("id", after), s.get("bench"), s["walk"]
            if "id" not in s:
                time.sleep(0.05)
            elif not b:
                k = w["taken"] if w["state"] == "walking" else 0
                if now != ("outside", k):
                    now = "outside", k
                    show(outside[min(k, 8 - k)])
            elif b["state"] == "showing":
                if b["stage"] != stage:
                    stage, wait = b["stage"], 8
                looks, wait = looks + 1, wait - 1
                if wait < 0 and stage and (now is None or views[now][0] != stage or b["kept"] > kept or looks > 8):
                    now = next(i for i in left if views[i][0] == stage)
                    left.remove(now)
                    looks, kept = 0, b["kept"]
                    show(views[now][1])

    def until(ok, within):
        t0, after = time.monotonic(), 0
        while time.monotonic() < t0 + within:
            s = ask("look?after=%d" % after)
            after = s.get("id", after)
            if ok(s):
                return s, time.monotonic() - t0
        return s, np.inf

    done = threading.Event()
    show(views[0][1])
    p = subprocess.Popen([sys.executable, "-c", "import sys; sys.path.insert(0, %r); import pi, runpy; sys.argv[1:] = ['live', '--rig', %r]; "
                          "runpy.run_module('stereo.field', run_name='__main__', alter_sys=True)" % (HERE, os.path.join(home, "rig.json"))],
                         cwd=SIM, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    threading.Thread(target=someone, daemon=True).start()
    try:
        while p.poll() is None:
            try:
                ask()
                break
            except OSError:
                time.sleep(0.2)
        page = subprocess.run(["node", os.path.join(HERE, "..", "live_board.js"), url, look], capture_output=True, text=True, timeout=150,
                              env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
        g = json.loads(page.stdout.strip().splitlines()[-1]) if page.stdout.strip() else {}
        out = lambda: float(rigs.misread(truth, rigs.read(os.path.join(home, "rig.json")), np.array([[0.0, 0.0, 100.0]]))[0][0])
        board = out()
        yield "the board on the phone, from the form to the ranges, plugged in the wrong way round", (
            g.get("errors") == [] and "That is all. Working it out" in g.get("said", []) and rigs.read(os.path.join(home, "rig.json")).cameras == (1, 0)), (
            "%s; %.2f px out at 100 m; %s" % (g.get("said"), board, page.stderr[-300:]))
        ask("walk", go=1)
        s, took = until(lambda s: s["walk"]["state"] in ("good", "refused"), 100)
        yield "then five steps, and it is right", s["walk"]["state"] == "good" and abs(out()) < 0.15, "%s after %.0f s; %.3f px out at 100 m" % (s["walk"], took, out())
        program, ages, off = Camera("127.0.0.1"), [], []
        for _ in range(8):
            look = program.look()
            ages.append(look.age)
            for it in filter(None, (look.at(u, SIZE[1] / 2 + 60) for u in (400, 800, 1200))):
                there = scene.true_range(place(SEED), truth, truth, np.array([it.u]), np.array([it.v]), step(0))[0]
                off.append((it.z - there) / (it.error * it.z / it.range))
        yield "a program of someone's gets the same ranges, right within their errors, less than a second after the pictures were taken", (
            len(off) > 12 and 0 < min(ages) and max(ages) < 1.0 and np.median(np.abs(off)) < 1.5), "%s s old; %s sigma off" % (np.round(ages, 2), np.round(off, 1))
        tell("stuck1")
        s, took = until(lambda s: s["trouble"], 10)
        try:
            program.look()
            said = ""
        except Trouble as e:
            said = str(e)
        tell.no_more("stuck1")
        t, back = until(lambda s: not s["trouble"] and s.get("middle"), 10)
        yield "a cable pulled and put back while it is looked at: the phone says which, and has ranges again", "connector 1" in s["trouble"] and back < 8, (
            "%s, after %.1f s; ranges %.1f s after it was back" % (s["trouble"], took, back))
        yield "and so is the program told", "connector 1" in said, said
    finally:
        done.set()
        p.terminate()
        p.wait()


PARTS = dict(nowhere=("true", nowhere), own_wifi=(OWN, own_wifi), steady=(ROUTE, steady), neighbours=("true", neighbours), neighbour=(None, neighbour),
             right=(ROUTE, loose((1,), ("the right one's", "the camera on connector 1"))), left=(ROUTE, loose((0,), ("the left one's", "the camera on connector 0"))),
             both=(ROUTE, loose((0, 1), ("either", "either camera"))), blink=(ROUTE, blink), missing=(ROUTE, missing), in_use=(ROUTE, in_use), other=(None, other),
             module3=(ROUTE, module3), light=(ROUTE, light), wifi_goes=(ROUTE, wifi_goes), again=(ROUTE, again), afternoon=(ROUTE, afternoon))


def one(name):
    import pi                                                  # before anything asks for Picamera2
    for row in PARTS[name][1](Told(os.environ["PRETEND"])):
        print(json.dumps([row[0], bool(row[1]), row[2] if isinstance(row[2], (int, str)) else str(row[2])]), flush=True)


def main():
    check = Report("rehearse")
    if "--look" in sys.argv:
        os.environ["LOOK"] = os.path.abspath(sys.argv[sys.argv.index("--look") + 1])
        os.makedirs(os.environ["LOOK"], exist_ok=True)
    os.environ.setdefault("LIBCAMERA_LOG_LEVELS", "*:FATAL")

    def run(name):
        with tempfile.TemporaryDirectory(prefix="pretend_") as at:
            p = subprocess.run(["unshare", "-n", "sh", "-c", 'ip link set lo up && %s && exec "$0" "$1" --part %s' % (PARTS[name][0], name),
                                sys.executable, os.path.abspath(__file__)], env=dict(os.environ, PRETEND=at), capture_output=True, text=True, timeout=400)
        rows = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("[")]
        return rows if rows and not p.returncode else rows + [["%s: to its end" % name, False, p.stderr[-1500:]]]

    names = [n for n, (net, _) in PARTS.items() if net]
    todo, out = iter(names[-1:] + names[:-1]), {}              # the longest first
    lock = threading.Lock()

    def work():
        while True:
            with lock:
                name = next(todo, None)
            if name is None:
                return
            out[name] = run(name)

    hands = [threading.Thread(target=work) for _ in range(4)]
    for h in hands:
        h.start()
    for h in hands:
        h.join()
    for name in names:
        for what, ok, detail in out[name]:
            check(what, ok, str(detail))
    return check.done()


if __name__ == "__main__":
    if "--part" in sys.argv:
        one(sys.argv[sys.argv.index("--part") + 1])
    else:
        sys.exit(main())
