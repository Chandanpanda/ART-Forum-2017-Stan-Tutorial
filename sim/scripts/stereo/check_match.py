"""The matcher, on rendered places whose every range is known.

    python3 sim/scripts/stereo/check_match.py [-v]

The camera is read exactly as it stands, so whatever is wrong is the
matcher's.  Three places, noise and blur as a Module 2 at half size.

   1  no bias at any range from 5 to 320 m, and a scatter under a tenth
   2  the window has to lean with the surface.  Must fail: held upright, it
      scatters more on walls seen at a slant and on the ground
   3  the vertical offset has to be solved.  Must fail: with the rows 0.7 px
      out of line and the offset held at zero, it scatters more
   4  OpenCV's bicubic moves a picture by the fraction it is read at.  Must
      fail: read that way, a level wall comes back shifted
   5  the window's size is the one that does best, or near it
   6  the sigma a match states of itself is the noise's: under the scatter
      there is, but not by more than a few times
   7  what the right camera cannot see is not matched.  Must fail: without
      the mark for "no picture here", the black wedge a straightened picture
      has at its edge is matched with the other picture's
"""
import sys

import cv2
from common import H, Report, W, camera, np, parallel, place, scene, shot, spread, step, tracks
from stereo import match

check = Report("check_match")
PLACES = (1, 2, 4)
BANDS = ((5, 30), (30, 100), (100, 320))
WINDOWS = (9, 11, 15, 21, 27)


def judged(job):
    """Every variant on one place: {name: [(bias, spread, n) a band]}, and
    more under names of their own."""
    seed, pair = job
    truth, _ = camera(seed)
    L, R = tracks.rectify(truth, *pair)
    c = match.corners(L, 3500)
    s = match.coarse(L, R, 240.0)
    d0, dx, dy = s.at(c[:, 0], c[:, 1])
    Z = scene.true_range(place(seed), truth, truth, c[:, 0], c[:, 1], step(1))
    want = truth.disparity(Z)
    # one set of points for every variant: those the shipped matcher accepts
    # and that are not beside an edge, where neighbours are at other ranges
    best = match.refine(L, R, c[:, 0], c[:, 1], d0, dx, dy)
    ok = best.good() & np.isfinite(Z) & (np.abs(best.d - want) < 0.5)
    # how much the surface leans, from the scene, where it is one plane
    q = match.WINDOW // 2
    at = lambda i, j: truth.disparity(scene.true_range(place(seed), truth, truth, c[:, 0] + i, c[:, 1] + j, step(1)))
    r, l, below, above = at(q, 0), at(-q, 0), at(0, q), at(0, -q)
    lean = np.hypot(r - l, below - above) / (2 * q)
    plane = np.maximum(np.abs(r + l - 2 * want), np.abs(below + above - 2 * want)) < 0.1

    def grade(m, extra=slice(None)):
        out = []
        for lo, hi in BANDS:
            k = ok & (Z >= lo) & (Z < hi)
            e = (m.d - want)[k]
            e = e[np.isfinite(e)]
            out.append((float(np.median(e)), spread(e), len(e)))
        return out

    out = {"shipped": grade(best)}
    for w in WINDOWS:
        out["window %d" % w] = grade(match.refine(L, R, c[:, 0], c[:, 1], d0, dx, dy, window=w))
    e = lambda m, k: spread((m.d - want)[k & np.isfinite(m.d)])
    upright = match.refine(L, R, c[:, 0], c[:, 1], d0)
    for name, lo, hi in (("slanted walls", 0.05, 0.2), ("ground", 0.4, 1.0)):
        g = ok & plane & (lean > lo) & (lean < hi)
        out[name] = (e(best, g), e(upright, g), int(g.sum()))
    # the right picture 0.7 px low: a pitch of half a milliradian
    M = np.float32([[1, 0, 0], [0, 1, 0.7]])
    low = cv2.warpAffine(R, M, (W, H), flags=cv2.INTER_LANCZOS4)
    out["rows out"] = tuple(e(match.refine(L, low, c[:, 0], c[:, 1], d0, dx, dy, vertical=v), ok) for v in (True, False))
    out["stated"] = float(np.median(best.sigma[ok]))
    # what it accepts that is something else altogether, and how much of that
    # the right camera could not have seen: left of its picture
    blind = np.isfinite(Z) & (c[:, 0] - want < -20)
    wrong = lambda m, k: int((m.good() & k & (np.abs(m.d - want) > 2.0)).sum())
    out["wrong"] = wrong(best, np.isfinite(Z)), int((best.good() & np.isfinite(Z)).sum())
    out["blind"] = wrong(best, blind), int(blind.sum())
    # the same with the mark painted over, corners looked for afresh
    L, R = np.maximum(L, 1), np.maximum(R, 1)
    c = match.corners(L, 3500)
    Z = scene.true_range(place(seed), truth, truth, c[:, 0], c[:, 1], step(1))
    want = truth.disparity(Z)
    out["unmarked"] = wrong(match.match(L, R, c[:, 0], c[:, 1], 240.0), np.isfinite(Z))
    return out


def main():
    for p in PLACES:
        place(p)                                       # made once, here, for every process to inherit
    shots = parallel(shot, [(p, camera(p)[0], step(1), p, None) for p in PLACES])
    got = parallel(judged, list(zip(PLACES, shots)))
    over = lambda name, k: [np.average([g[name][b][k] for g in got], weights=[g[name][b][2] for g in got]) for b in range(len(BANDS))]

    bias = max(abs(g["shipped"][b][0]) for g in got for b in range(len(BANDS)))
    s = over("shipped", 1)
    check("no bias from 5 to 320 m, to 0.015 px (1)", bias < 0.015, "worst %.4f; %s" % (bias, [[round(q[0], 4) for q in g["shipped"]] for g in got]))
    check("a scatter under a tenth of a pixel (1)", max(s) < 0.1, "%s px, near to far, over %d points" % (
        np.round(s, 3), sum(q[2] for g in got for q in g["shipped"])))
    wrong, taken = (sum(g["wrong"][k] for g in got) for k in (0, 1))
    check("under 1 in 100 of what it accepts is something else altogether (1)", wrong < 0.01 * taken, "%d of %d" % (wrong, taken))
    for name in ("slanted walls", "ground"):
        a, b = (np.mean([g[name][k] for g in got]) for k in (0, 1))
        check("must fail: an upright window, on %s (2)" % name, b > 1.4 * a, "%.3f px leaning with it, %.3f upright, %d points" % (
            a, b, sum(g[name][2] for g in got)))
    a, b = (np.mean([g["rows out"][k] for g in got]) for k in (0, 1))
    check("must fail: rows out of line, looked for along the row only (3)", b > 1.3 * a, "%.3f px solved, %.3f held at zero" % (a, b))

    # a level wall, every pixel read at the same fraction, by both kernels
    x = np.arange(4096)
    rng = np.random.default_rng(0)
    f = np.fft.rfftfreq(4096)
    S = np.exp(2j * np.pi * rng.random(f.size)) * np.exp(-2 * (np.pi * f * 0.75) ** 2) * (f > 1e-3) / np.maximum(f, 1e-3)
    row = lambda by: np.fft.irfft(S * np.exp(2j * np.pi * f * by), 4096)
    im, slope = np.tile(row(0).astype(np.float32), (17, 1)), (row(0.01) - row(-0.01)) / 0.02
    moved = {}
    for name, how in (("bicubic", cv2.INTER_CUBIC), ("shipped", match.READ)):
        q = []
        for t in np.arange(1, 32) / 32.0:
            at = (x[100:-100] + t).astype(np.float32)[None]
            r = cv2.remap(im, at, np.full_like(at, 8), how)[0] - row(t)[100:-100]
            g = slope[100:-100]
            q.append((r @ g) / (g @ g))
        moved[name] = float(np.abs(q).max())
    check("must fail: OpenCV's bicubic, which moves what it reads (4)", moved["bicubic"] > 0.02 and moved["shipped"] < 0.01,
          "by up to %.4f px; the one in use by %.4f" % (moved["bicubic"], moved["shipped"]))

    size = {w: float(np.sqrt(np.mean(np.square(over("window %d" % w, 1))))) for w in WINDOWS}
    check("no other window does better by more than a tenth (5)", size[match.WINDOW] < 1.1 * min(size.values()),
          ", ".join("%d: %.3f" % q for q in size.items()))
    ratio = float(np.mean(s)) / np.mean([g["stated"] for g in got])
    check("a match's own sigma is one to four times under its scatter (6)", 1.0 < ratio < 4.0, "%.1f" % ratio)
    seen, all_ = (sum(g["blind"][k] for g in got) for k in (0, 1))
    check("under 1 in 100 of what only the left camera sees is matched (7)", seen < 0.01 * max(all_, 1), "%d of %d" % (seen, all_))
    bare = sum(g["unmarked"] for g in got)
    check("must fail: the edges of the pictures not marked (7)", bare > 2 * wrong, "%d wrong matches, %d with the mark" % (bare, wrong))
    return check.done()


if __name__ == "__main__":
    sys.exit(main())
