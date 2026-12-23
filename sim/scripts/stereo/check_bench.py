"""The bench: the page with the chessboard, finding it in a picture, what its
corners say of two lenses, and the guide that asks for the pictures.

    python3 sim/scripts/stereo/check_bench.py [-v]

   1  the page has the squares it says, of the size it says, and is a PDF
   2  corners are read as truly as by OpenCV's best way and several times
      faster, sharp or as blurred as close to a lens that is set for far away
   3  the adjustment's derivatives are the derivatives
   4  a board that is bent, twisted and printed too long does no harm, and its
      shape comes out.  Must fail: taking it for flat, and taking it to be the
      same in every view
   5  corners under a hand, guessed up to 30 px off, are found out.  Must
      fail: believing them all
   6  a lens is as wrong as it is said to be; and one said to be known to
      ENOUGH_PX is one that walking finishes.  Must fail: letting pixels be
      other than square, which the walk vouches for all the same
   7  what cannot be calibrated is refused in words, and a rule misread too
   8  the guide: every picture it keeps brings something, none is kept on the
      board's way there, it knows which edge is nearer, which camera is the
      left one and when one is upside down, and it goes round again until it
      is sure
   9  a board held free in two hands, which flexes as well, does as well as one
      leant on something.  Must fail: taking it to be still while it is read
      out
"""
import re
import sys
import time

import check_bundle
from common import (BASELINE, BOARD, FIRM, FREE, H, RESTED, Report, SQUARE, W, anyhow, as_seen, bench, board, camera, corners, cv2, drift, guide,
                    held_up, lens_error, np, parallel, rodrigues, scene, sheet_shot)
from stereo import bundle
from stereo.field import tasks

check = Report("check_bench")
SURE, ROUGH = 24, 24          # simulated cameras calibrated as the guide would, and from one round with corners that are hard to read


# =================================================================== THE PAGE
def squares(pdf):
    """[(x, y, across, down)] mm of what is painted black, the line's length,
    the sheet and whether every object is where the index says."""
    s = pdf.decode("ascii")
    k = float(re.search(r"^([\d.]+) 0 0 \1 0 0 cm", s, re.M).group(1)) * 25.4 / 72             # mm to the unit it is drawn in
    black = [tuple(k * float(q) for q in m) for m in re.findall(r"^(\S+) (\S+) (\S+) (\S+) re f$", s, re.M)]
    long = max(k * abs(float(b) - float(a)) for a, b in re.findall(r"^(\S+) \S+ m (\S+) \S+ l S$", s, re.M))
    page = [float(q) * 25.4 / 72 for q in re.search(r"/MediaBox \[0 0 (\S+) (\S+)\]", s).groups()]
    at = [int(q) for q in re.findall(r"^(\d{10}) 00000 n", s, re.M)]
    whole = all(s[a:].startswith("%d 0 obj" % (n + 1)) for n, a in enumerate(at)) and s[int(re.search(r"startxref\n(\d+)", s).group(1)):].startswith("xref")
    return black, long, page, whole


def the_page():
    for name in ("A4", "A3", "A2"):
        (across, down), a, want = board.drawing(name)
        black, long, page, whole = squares(board.pdf(name))
        said = [int(q) for q in re.search(r"(\d+) x (\d+) squares of (\d+) mm.*this line is (\d+) mm", board.pdf(name).decode("ascii")).groups()]
        x, y = np.array(black)[:, 0], np.array(black)[:, 1]
        edge = min(x.min(), y.min(), across - x.max() - a, down - y.max() - a)
        check("page: %s has every square where it belongs, %d mm, and says so (1)" % (name, a),
              whole and np.allclose(page, (across, down), atol=1e-3) and len(black) == (BOARD[0] + 1) * (BOARD[1] + 1) // 2 == len(want)
              and np.allclose(sorted(black), sorted((p, down - q - h, w, h) for p, q, w, h in want)) and said == [BOARD[0] + 1, BOARD[1] + 1, a, round(long)]
              and edge >= 0.9 * a, "%d black, line %.1f mm, %.0f mm of white round it" % (len(black), long, edge))


# ================================================================ THE CORNERS
def reading(job):
    """One picture of the page: (rms px, s it took) for our corners and for
    cv2's best; NaN px where the board was not found."""
    seed, near, blur = job
    _, built = camera(seed)
    rng = np.random.default_rng(seed)
    while True:
        pos, turn = anyhow(rng, near)
        want = as_seen(built, corners() @ turn.T + pos, rng, 0.0)["L"]
        if want is not None:
            break
    im = sheet_shot((built, "L", pos, turn, 0.0, seed, scene.Sensor(blur_px=blur)))[0]
    out = []
    for find in (lambda: bench.find_board(im, BOARD, (bench.SMALL * (1 if near else 2),)),                  # as the guide asks
                 lambda: cv2.findChessboardCornersSB(im, BOARD, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)[1]):
        t0 = time.perf_counter()
        c = find()
        out.append((np.sqrt(np.mean((c.reshape(-1, 2) - want) ** 2)) if c is not None else np.nan, time.perf_counter() - t0))
    return out


# ================================================================ THE CAMERAS
def walked(truth, rig, seed):
    """[(px that is left far off, does the walk vouch for it)] after a straight
    walk and one round a corner."""
    out, rng = [], np.random.default_rng(1000 + seed)
    for way in ({}, dict(frames=7, turn=0.5)):
        tr, _, _ = check_bundle.walk(truth, rng, **way)
        try:
            sol = bundle.calibrate(tr, rig, drift.prior(rig), seed)
            out.append((float(np.sqrt(np.mean(check_bundle.far_error(truth, sol.rig) ** 2))), tasks.trusted(sol)[0]))
        except ValueError:
            out.append((np.inf, False))
    return out


def believed(seen, built, truth, seed, walk=True):
    """What comes of these corners: {stated, true: px for each lens; walked;
    the Adjustment's own}."""
    a = bench.adjusted(seen, (W, H), BOARD, SQUARE)
    rig = bench.replace(bench.as_rig(a, (W, H), np.linalg.norm(built.bench_b)), rolling=False)          # as check_bundle's walk is
    return dict(stated=[a.unsure(s, (W, H)) for s in (0, 1)], noise=a.noise, hand=a.hand, give=a.give, wrong=int((~a.good).sum()), corners=a.good.size, proud=a.proud(),
                true=[lens_error(rig.bench_left, built.left), lens_error(rig.bench_right, built.right)], walked=walked(truth, rig, seed) if walk else [])


def one_camera(job):
    """A pair taped to a bar any old how, and calibrated from a board bent,
    twisted and too long, in hands of every sort.  job: (seed, whether as the
    guide would have it, or after one round with corners that are hard to
    read)."""
    seed, sure = job
    rng = np.random.default_rng(300 + seed)
    truth, built = camera(seed, crooked=np.radians(4))
    X = corners(rng.uniform(-3e-3, 3e-3), rng.uniform(-3e-3, 3e-3), rng.uniform(-1e-3, 1e-3))
    if not sure:
        guide.Guide.sure = lambda self: None
    how = (RESTED, FIRM, FREE)[seed % 3]
    g, poses = held_up(built, rng, X, rng.choice([0.05, 0.1, 0.2] if sure else [0.2, 0.35]), how)
    out = dict(stage=g.stage, kept=g.kept, how=how, bow=np.ptp((X - X.mean(0)) @ np.linalg.svd(X - X.mean(0))[2][2]))

    def supposing(walk=True, **what):
        """What comes of it with some of bench.py's constants put to these."""
        keep = {k: getattr(bench, k) for k in what}
        for k, v in what.items():
            setattr(bench, k, v)
        try:
            return believed(g.seen, built, truth, seed, walk)
        finally:
            for k, v in keep.items():
                setattr(bench, k, v)

    out["solved"] = supposing()
    if not sure:
        out["any shape"] = supposing(PIXELS=1.0)
        return out
    if how == FREE:
        out["still"], out["stiff"] = supposing(HAND_M=1e-9, HAND_RAD=1e-9), supposing(False, GIVE_M=1e-9)
    else:
        out["flat"] = supposing(BOW_M=1e-7, PRINT_M=1e-7, GIVE_M=1e-9)
    # a hand over one to three corners of every fourth picture
    n = 0
    for c in (c for s in "LR" for c in g.seen[s] if c is not None):
        if rng.random() < 0.25:
            k, a, r = rng.choice(len(c), rng.integers(1, 4), replace=False), rng.uniform(0, 2 * np.pi, 3), rng.uniform(3, 30, 3)
            c[k] += np.stack([r * np.cos(a), r * np.sin(a)], 1)[:len(k)]
            n += len(k)
    return dict(out, hand=supposing(False), guessed=n, **{"all believed": supposing(False, WRONG=np.inf)})


def derivatives():
    """The largest difference between a derivative and a difference quotient,
    of the largest in its column."""
    _, built = camera(1)
    rng = np.random.default_rng(1)
    g, _ = held_up(built, rng, corners(2e-3), 0.1, FREE)
    a = bench.adjusted(g.seen, (W, H), BOARD, SQUARE)
    views = [a.views[0], a.views[g.kept // 2], a.views[-1]]                                 # both, and one of each
    few = bench.Adjustment(views, a.obj, [a.x[:9], a.x[9:18]], (rodrigues(a.x[18:21]), a.x[21:24]), H)
    x = few.x0.copy()
    x[few.PAIR:few.POSES] = a.x[a.PAIR:a.POSES]
    x[9:18] = a.x[9:18]
    for p in range(few.POSES, len(x), few.VIEW):
        x[p + 6:p + 15] = rng.normal(0, 1, 9) * np.repeat([bench.HAND_RAD, bench.HAND_M, bench.GIVE_M], 3)
    size = np.r_[np.tile([1, 1, 1, 1, 1e-3, 1e-3, 1e-5, 1e-5, 1e-3], 2), np.full(len(x) - 18, 1e-6)]

    def lay(x):
        r, J = [], []
        for i, miss, D in few.misses(x):
            r.append(miss.ravel())
            J.append(np.zeros((miss.size, len(x))))
            np.add.at(J[-1].T, i, D.T)
        return np.concatenate(r), np.concatenate(J)

    J, worst = lay(x)[1], 0.0
    for j in range(len(x)):
        e = np.eye(len(x))[j] * size[j]
        by = (lay(x + e)[0] - lay(x - e)[0]) / (2 * size[j])
        worst = max(worst, np.abs(by - J[:, j]).max() / max(np.abs(by).max(), 1e-9))
    return worst, len(x)


# ================================================================== THE GUIDE
def refused(f):
    try:
        f()
    except ValueError as e:
        return str(e)
    return ""


def in_words():
    """7: what each hopeless set of pictures is told."""
    truth, built = camera(2)
    rng = np.random.default_rng(2)
    g, poses = held_up(built, rng, corners())
    make = lambda seen, b=BOARD: refused(lambda: bench.from_corners(seen, (W, H), b, SQUARE))
    none = [None] * g.kept
    both = [i for i, (l, r) in enumerate(zip(g.seen["L"], g.seen["R"])) if l is not None and r is not None]
    alone = {s: [None if i in both and s == "R" else c for i, c in enumerate(g.seen[s])] for s in "LR"}
    dim = {s: [None if c is None else c + rng.normal(0, 0.8, c.shape).astype(np.float32) for c in g.seen[s]] for s in "LR"}
    for what, said, want in (
            ("cameras plugged in the other way round", make({"L": g.seen["R"], "R": g.seen["L"]}), "the other way round"),
            ("a camera that never saw the board", make({"L": g.seen["L"], "R": none}), "only 0 pictures"),
            ("a board that is never before both", make(alone), "to both cameras"),
            ("a board that reads the same upside down", make(g.seen, (8, 6)), "upside down"),
            ("corners that are hard to read", make(dim), "better light"),
            ("the lenses measured in centimetres", refused(lambda: g.rig(BASELINE / 10)), "says 950.  Measure both again")):
        check("refused in words: %s (7)" % what, want in said, said or "it was not refused")
    g.measured(0.97 * SQUARE)                                           # as it was printed to fit the page, and somebody took its word for 33 mm
    small = refused(lambda: g.rig(BASELINE))
    g.measured(SQUARE)
    check("and once it is measured right the same pictures will do (7)", "Measure both again" in small and g.rig(BASELINE).B == BASELINE, small)


def the_guide():
    """8"""
    _, built = camera(4)
    rng = np.random.default_rng(4)
    X = corners()

    def before(stage, pos, turn):
        Y = X @ turn.T + pos
        Y = Y + [BASELINE / 2, 0, 0] if stage == "both" else Y @ built.R + built.b if stage == "R" else Y
        return {s: c for s, c in as_seen(built, Y, rng).items() if stage in ("both", s)}

    new = lambda: held_up(built, rng, X, most=0)[0]
    # which edge is nearer: turned about the upright axis its left edge comes forward when the turn takes +x to +z
    far, turns = np.array([0.0, 0.0, 2.2]), dict(left=[0, -0.6, 0], right=[0, 0.6, 0], top=[0.6, 0, 0], bottom=[-0.6, 0, 0])
    said = {}
    for edge, turn in turns.items():
        T = rodrigues(turn)
        near = {"left": X[:, 0].argmin(), "right": X[:, 0].argmax(), "top": X[:, 1].argmin(), "bottom": X[:, 1].argmax()}[edge]
        assert (X @ T.T)[near, 2] < -0.04
        g = new()
        for t in (0.0, 0.5):
            g.judge(before("both", far, T), t)
        said[edge] = g.word, set(guide.LEANS) - g.todo["both"]
    check("guide: it knows which edge is the nearer (8)", all(v == ("got", {k}) for k, v in said.items()), str(said))

    g = new()
    T = rodrigues(turns["left"])
    words = []
    for t, dx in ((0.0, 0.0), (0.3, 0.1), (0.6, 0.1), (0.9, 0.1)):         # it is still coming; there; still there; and nothing new
        g.judge(before("both", far + [dx, 0, 0], T), t)
        words.append(g.word)
    check("guide: a picture is taken once the board is there, and once (8)", words == ["moving", "moving", "got", "had"] and g.kept == 1, str(words))
    said = []
    for readout_s in (0.005, 0.024):                                        # drifting by 150 px a second, before a quick camera and a slow one
        q = new()
        q.readout_s = readout_s
        for t, dx in ((0.0, 0.0), (0.3, 45 * far[2] / built.f)):
            q.judge(before("both", far + [dx, 0, 0], T), t)
        said.append(q.word)
    check("guide: and there means for as long as this camera takes to read out (8)", said == ["got", "moving"], str(said))
    q = new()
    q.todo["both"] = set()
    for t in (0.0, 0.3):
        q.judge(before("L", far, T), t)
    check("guide: up close to a lens, a board that is still two metres off is sent closer (8)", (q.stage, q.word, q.kept) == ("L", "far", 0), "%s, %s" % (q.stage, q.word))
    c, over = before("both", far, T), lambda c: np.array([W, H], np.float32) - 1 - c
    said = {}
    for what, seen in (("one camera misses it", {"L": c["L"], "R": None}), ("the cameras are the other way round", {"L": c["R"], "R": c["L"]}),
                       ("one is upside down", {"L": c["L"], "R": over(c["R"])}), ("the bar is held upside down", {"L": over(c["R"]), "R": over(c["L"])})):
        q = new()
        for t in (0.0, 0.3):
            q.judge(seen, t)
        said[what] = q.word, q.kept
    check("guide: it sees when one camera misses the board, is the other one, or is the other way up, and minds no bar held upside down (8)",
          list(said.values()) == [("unseen", 0), ("swapped", 0), ("turned", 0), ("got", 1)], str(said))

    g, poses = held_up(built, np.random.default_rng(9), X)
    order = [s for s, _, _ in poses]
    left = {s: np.concatenate([c for i, c in enumerate(g.seen[s]) if order[i] == s]) for s in "LR"}
    reach = {s: len({(int(v * guide.DOWN / H), int(u * guide.ACROSS / W)) for u, v in c}) for s, c in left.items()}
    check("guide: both cameras first, then the left, then the right, each to every part of its picture (8)",
          order == sorted(order, key="both L R".split().index) and not g.stage and set(reach.values()) == {guide.ACROSS * guide.DOWN} and len(order) < 40,
          "%s; parts reached %s" % (" ".join(order), reach))

    rounds, whys = 0, []
    real = guide.Guide.sure

    def counted(self):
        nonlocal rounds
        real(self)
        rounds += 1
        whys.append(self.why)
    guide.Guide.sure = counted
    g, poses = held_up(built, np.random.default_rng(10), X, 0.45)
    guide.Guide.sure = real
    r = g.rig(BASELINE)
    check("guide: corners that are hard to read make it go round again, and say why, until it is sure (8)",
          rounds > 2 and any("once more" in w for w in whys) and whys[-1] == "" and not g.stage and abs(r.B - BASELINE) < 1e-9, "%d rounds; %s" % (rounds, whys))


def main():
    the_page()

    # 2 -------------------------------------------------------------- the corners
    jobs = [(k, near, blur) for near, blur in ((True, 0.45), (True, 2.5), (False, 0.45)) for k in range(8)]          # a disc 10 px wide has 2.5 for its
                                                                                # sigma, and that is half a metre to a Camera Module 3 focused far away
    got = np.array(parallel(reading, jobs)).reshape(3, 8, 2, 2)
    e, t = np.sqrt(np.nanmean(got[..., 0] ** 2, 1)), np.median(got[..., 1], 1)
    of = "%s sharp close to, %s out of focus, %s two metres off"
    lost = np.isnan(got[..., 0]).sum((0, 1))
    check("corners: read to a twentieth of a pixel, and as truly as by cv2's best way (2)",
          e[:, 0].max() < 0.05 and np.hypot.reduce(e[:, 0]) < 1.1 * np.hypot.reduce(e[:, 1]) and lost[0] < 3,
          (of + " px; cv2 " + of + "; not found %d and %d of %d") % (*("%.3f" % q for q in e.T.ravel()), *lost, len(jobs)))
    check("corners: and at least five times faster (2)", (t[:, 0] < t[:, 1] / 5).all(), (of + " ms; cv2 " + of) % tuple("%.0f" % q for q in 1e3 * t.T.ravel()))

    # 3 ---------------------------------------------------------- the derivatives
    worst, n = derivatives()
    check("the adjustment's derivatives, all %d (3)" % n, worst < 1e-4, "worst %.1e of its own size" % worst)

    # 4, 5, 6, 9 ----------------------------------------------------- the cameras
    got = parallel(one_camera, [(s, True) for s in range(SURE)] + [(SURE + s, False) for s in range(ROUGH)])
    sure, rough = got[:SURE], got[SURE:]
    firm, free = [q for q in sure if q["how"] != FREE], [q for q in sure if q["how"] == FREE]
    floor = tasks.CALIBRATION_FLOOR_PX
    lens = lambda g, how: np.array([max(q[how]["true"]) for q in g])
    far = lambda g, how: np.array([w[0] for q in g for w in q[how]["walked"]])
    say = lambda g, how: "%.2f px typical, %.2f worst; %.3f px far off once walked, worst %.3f" % (
        np.median(lens(g, how)), lens(g, how).max(), np.median(far(g, how)), far(g, how).max())
    check("a guided person gets there every time (8)", not any(g["stage"] for g in got), "with %s pictures leant on something, elbows in, at arm's length" % ", ".join(
        "%d to %d" % (min(n), max(n)) for n in ([g["kept"] for g in sure if g["how"] == how] for how in (RESTED, FIRM, FREE))))
    out = np.array([q["solved"]["proud"] - q["bow"] for q in firm])
    check("a bent board: its shape comes out, to half a millimetre (4)", np.abs(out).max() < 5e-4 and max(q["bow"] for q in firm) > 2e-3,
          "%.2f mm at worst; the boards are up to %.1f mm from flat" % (1e3 * np.abs(out).max(), 1e3 * max(q["bow"] for q in firm)))
    check("a bent board: every lens within twice what is asked of it, and walking then finishes (4)",
          lens(firm, "solved").max() < 2 * bench.ENOUGH_PX and far(firm, "solved").max() < floor, say(firm, "solved"))
    check("must fail: the same boards taken for flat, as is usual: walking does not finish one in six or more (4)",
          np.median(lens(firm, "flat")) > 5 * np.median(lens(firm, "solved")) and np.mean(far(firm, "flat") > floor) > 1 / 6, "%s, %d of %d over %.2f" % (
              say(firm, "flat"), (far(firm, "flat") > floor).sum(), len(far(firm, "flat")), floor))
    check("at arm's length, and flexing: walking finishes those too (9)", np.median(lens(free, "solved")) < 1.0 and np.mean(far(free, "solved") < floor) > 0.9, say(free, "solved"))
    rms = lambda how: np.sqrt(np.mean(lens(free, how) ** 2))
    check("must fail: hands taken to be still (9)", rms("still") > 1.5 * rms("solved") and far(free, "still").max() > floor, say(free, "still"))
    check("must fail: a board taken to be the same in every view (4)", np.median(lens(free, "stiff")) > 2 * np.median(lens(free, "solved")),
          "%.2f px typical, %.2f worst" % (np.median(lens(free, "stiff")), lens(free, "stiff").max()))
    a, h, all_ = lens(sure, "solved"), lens(sure, "hand"), lens(sure, "all believed")
    n, left, of = sum(q["guessed"] for q in sure), sum(q["hand"]["wrong"] for q in sure), sum(q["hand"]["corners"] for q in sure)
    check("a hand over the board: the corners it hides are left out and hardly another, and the lenses are as good (5)",
          0.98 * n <= left < n + 0.01 * of and np.median(h) < 1.3 * np.median(a), "%d of %d hidden, %d left out; %.2f px typical, %.2f without a hand" % (
              n, of, left, np.median(h), np.median(a)))
    check("must fail: believing every corner (5)", np.median(all_) > 5 * np.median(a), "%.2f px typical" % np.median(all_))

    s, t = np.array([(q["solved"]["stated"], q["solved"]["true"]) for q in got]).transpose(1, 0, 2).reshape(2, -1)
    check("a lens is as wrong as it is said to be: two in three within what is stated, 19 in 20 within twice (6)", np.mean(t < s) > 0.65 and np.mean(t < 2 * s) > 0.93,
          "%.0f%% and %.0f%% of %d" % (100 * np.mean(t < s), 100 * np.mean(t < 2 * s), len(s)))
    ok = [q for q in got if max(q["solved"]["stated"]) <= bench.ENOUGH_PX]
    check("known to %.1f px, walking finishes it: under %.2f px far off, 19 times in 20 (6)" % (bench.ENOUGH_PX, floor),
          len(ok) >= SURE and np.mean(far(ok, "solved") < floor) >= 0.95, "%d of %d walks, worst %.3f" % ((far(ok, "solved") < floor).sum(), len(far(ok, "solved")), far(ok, "solved").max()))
    e, trust = far(rough, "any shape"), np.array([w[1] for q in rough for w in q["any shape"]["walked"]])
    check("must fail: pixels of any shape, and one walk in six or more is not finished, which nothing after the bench notices (6)",
          np.mean(e > floor) > 1 / 6 and trust[e > floor].any(), "%d of %d walks over it, worst %.2f, %d of those vouched for; %d of them with square ones" % (
              (e > floor).sum(), len(e), e.max(), trust[e > floor].sum(), (far(rough, "solved") > floor).sum()))

    in_words()
    the_guide()
    return check.done()


if __name__ == "__main__":
    sys.exit(main())
