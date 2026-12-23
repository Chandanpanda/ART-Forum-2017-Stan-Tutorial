"""The bench calibration: two lenses and how one sits against the other, from
a printed chessboard (board.py).

Each lens is calibrated from every picture ITS camera sees the board in; the
pair's pose then comes from the pictures where both do.  A metre of baseline
means the board has to be a couple of metres off for that, which is far for a
sheet of paper, so the pose is only a start.  `walk` finishes it, and only
needs it good to a few milliradians.

THE BOARD IS NOT WHAT WAS PRINTED.  A sheet that stands one millimetre proud
in the middle, which nobody sees, put the lenses 8 px out where the usual way
(Zhang 2000, OpenCV's) takes it for flat, and no walking mended that.  So
where each corner really is on the board is solved for along with the lenses
(Strobl & Hirzinger 2011), by one adjustment over all the pictures of both
cameras.  Then 5 mm does no harm, nor a printer that stretches one way.  What
the board must not do is change between pictures.

A HAND OVER THE EDGE of the board does not always stop it being found: one
time in four it is, with the covered corners guessed, some of them 20 px out.
So corners that are far out of what all the others say are left out.

IT SAYS WHEN IT IS NOT ENOUGH.  The adjustment knows how sure it is of each
lens, and on simulated cameras that told which ones walking could finish:
ENOUGH_PX.

Hold the board so that it fills the picture, leans every way and reaches into
the corners, eight or nine times for each camera; and four or five times from
2 m, with the board in both pictures.  `live` leads through it.
"""
from dataclasses import replace

import cv2
import numpy as np

from batline.rig.lens import Lens, rodrigues, rvec

from .. import match
from ..rig import I_B, I_L, I_R, I_W, NC, StereoRig, across

GLOBAL_SHUTTER = ("imx296", "ov9281", "ov7251")      # the ones sold for the Pi; every other camera for it rolls
MIN_VIEWS = 6             # Zhang's method needs 3; the rest pay for the distortion and the board's shape
SMALL = 410               # px across: large enough to find a board on that fills a third of the picture, and thirty times quicker
CORNER_PX = 0.1           # 1 sigma of a corner on a real picture, until the fit says otherwise
CREEP_PX = 0.2            # and of how far the board has moved between the first line read out and the last: live.py holds it to that
BOW_M, PRINT_M = 5e-3, 5e-4       # 1 sigma of where a corner is on the board: off its plane, and along it, where a printer
                          # is out by up to a third of a percent
WRONG = 5.0               # sigmas out, and a corner is not where it was said to be: one good one in 270,000
ENOUGH_PX = 0.5           # rms over the picture, what may still be wrong with a lens that is free to point where it likes.
                          # Up to here all of 126 walks came under the budget's 0.15 px; beyond 0.7, 15 of 68 did not, and
                          # the walk vouched for every one of them (check_bench tries it again)
TRUST = 3.0               # times the adjustment's own standard deviations, for what no simulation has thought of
POSE_RAD, POSE_M = 5e-3, 5e-3     # 1 sigma allowed the pair's pose from a sheet two metres away:
                          # far more than it takes (check_field), and all that `walk` needs


# ================================================================ THE CORNERS
def find_board(im, board, sizes=(SMALL, 2 * SMALL, 4 * SMALL)):
    """(N, 2) corner positions in cv2's pixels, or None.  The board is found
    on a copy shrunk to `sizes` px across, which is quick, and each corner then
    put where the edges round it meet on the picture itself (Foerstner &
    Guelch 1987, cv2's cornerSubPix).  That is as near the truth as cv2's own
    best way and ten to forty times as fast (check_bench)."""
    for across in sizes:
        k = max(1, int(round(im.shape[1] / across)))
        ok, c = cv2.findChessboardCornersSB(match.shrink(im, k), board)
        if ok:
            break
    else:
        return None
    c = c.reshape(-1, 2).astype(np.float32) * k + (k - 1) / 2.0
    g = c.reshape(board[1], board[0], 2)
    apart = min(np.hypot(*np.moveaxis(np.diff(g, axis=a), -1, 0)).min() for a in (0, 1))
    w = max(2, int(apart / 3))                                    # so that the next corner's edges stay out of it
    return cv2.cornerSubPix(im, c.reshape(-1, 1, 2), (w, w), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 1e-3)).reshape(-1, 2)


def flat(board, square):
    """The board's corners on the board, m, as printed."""
    g = np.zeros((board[0] * board[1], 3), np.float32)
    g[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2) * square
    return g


# ============================================================= THE ADJUSTMENT
# A lens here is cv2's nine numbers: fx fy cx cy k1 k2 p1 p2 k3.
def matrix(q):
    return np.array([[q[0], 0, q[2]], [0, q[1], q[3]], [0, 0, 1.0]])


def nominal(size):
    """A lens nothing is known of: 53 degrees across."""
    return np.array([size[0], size[0], (size[0] - 1) / 2.0, (size[1] - 1) / 2.0, 0, 0, 0, 0, 0], float)


def simplest(views, obj, size):
    """A lens to start from: its focal length and nothing else.  Asked for
    more, a bent board is explained by an impossible lens and there is no way
    back from it."""
    _, K, _, _, _ = cv2.calibrateCamera([obj] * len(views), views, size, matrix(nominal(size)), None, flags=cv2.CALIB_USE_INTRINSIC_GUESS
                                        | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_ZERO_TANGENT_DIST
                                        | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    return np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2], 0, 0, 0, 0, 0])


def where(obj, corners, q):
    """The board's pose before a camera, (rotation vector, translation)."""
    _, r, t = cv2.solvePnP(obj, corners, matrix(q), q[4:])
    return r.ravel(), t.ravel()


class Adjustment:
    """Everything the pictures say, at once: two lenses, the right camera's
    pose against the left's, each corner's place on the board, and for every
    view where the board was and how it crept while the picture was read out.
    Levenberg-Marquardt on the normal equations, and again without the corners
    that turn out to be wrong."""
    LENS, PAIR = 18, 24                                           # the lenses end here, and the pair's pose here

    def __init__(self, views, obj, lenses, pair, H):
        """views: [(corners in the left picture, in the right one)], either
        None; lenses, pair: where to start, the pair as (R, T) with
        X_right = R X_left + T."""
        self.H, self.obj, self.views = H, obj - obj.mean(0), views
        self.seen = [(i, s) for i, v in enumerate(views) for s in (0, 1) if v[s] is not None]
        R, T = pair
        poses = []
        for v in views:
            s = 0 if v[0] is not None else 1
            r, t = where(self.obj, v[s], lenses[s])
            if s:                                                 # only the right one sees it: said in the left one's frame all the same
                r, t = rvec(R.T @ rodrigues(r)), R.T @ (t - T)
            poses.append(np.concatenate([r, t]))
        n = 3 * len(obj)
        self.POSES = self.PAIR + n
        self.CREEP = self.POSES + 6 * len(views)
        self.x0 = np.concatenate([*lenses, rvec(R), T, np.zeros(n), *poses, np.zeros(2 * len(self.seen))])
        s = np.full(len(self.x0), np.inf)                         # 1 sigma of what is known beforehand
        s[:self.PAIR] = np.r_[np.tile(np.r_[np.full(4, self.x0[0]), 1, 1, 0.1, 0.1, 1], 2), 1, 1, 1, 10, 10, 10]       # next to nothing
        s[self.PAIR:self.POSES] = np.tile([PRINT_M, PRINT_M, BOW_M], len(obj))
        s[self.POSES:self.CREEP] = 1e3
        s[self.CREEP:] = CREEP_PX
        self.known = 1.0 / s ** 2
        self.good = np.ones((len(self.seen), len(obj)), bool)     # the corners believed, picture by picture

    def misses(self, x):
        """For each picture: (what it moves, the corners' misses px (2N,), their
        derivatives)."""
        X = self.obj + x[self.PAIR:self.POSES].reshape(-1, 3)
        N = len(X)
        for j, (i, s) in enumerate(self.seen):
            p = self.POSES + 6 * i
            pose = r, t = x[p:p + 3], x[p + 3:p + 6]
            if s:
                r, t, *D = cv2.composeRT(r, t, x[self.LENS:self.LENS + 3], x[self.LENS + 3:self.PAIR])
                D = np.block([[D[0], D[1], D[2], D[3]], [D[4], D[5], D[6], D[7]]])
            q = x[9 * s:9 * s + 9]
            at, J = cv2.projectPoints(X.reshape(-1, 1, 3), r, t, matrix(q), q[4:])
            by_pose, by_lens = J[:, :6], J[:, 6:15]
            by_board = np.zeros((2 * N, 3 * N))
            k = np.arange(N)
            dX = J[:, 3:6].reshape(N, 2, 3) @ cv2.Rodrigues(np.asarray(r))[0]
            for a in range(2):
                for b in range(3):
                    by_board[2 * k + a, 3 * k + b] = dX[:, a, b]
            c = self.CREEP + 2 * j
            down = self.views[i][s][:, 1] / self.H - 0.5
            by_creep = np.zeros((2 * N, 2))
            by_creep[0::2, 0] = by_creep[1::2, 1] = down
            parts = [(9 * s, by_lens), (p, by_pose @ D[:, :6] if s else by_pose), (self.PAIR, by_board), (c, by_creep)]
            if s:
                parts.append((self.LENS, by_pose @ D[:, 6:]))
            miss = at.reshape(-1, 2) + down[:, None] * x[c:c + 2] - self.views[i][s]
            yield np.concatenate([np.arange(a, a + J.shape[1]) for a, J in parts]), miss, np.concatenate([J for _, J in parts], 1)

    def normal(self, x):
        A, g, cost = np.diag(self.known), self.known * (x - self.x0), float(self.known @ (x - self.x0) ** 2)
        for good, (i, miss, J) in zip(self.good, self.misses(x)):
            miss, J = miss[good].ravel() / CORNER_PX, J[np.repeat(good, 2)] / CORNER_PX
            A[np.ix_(i, i)] += J.T @ J
            g[i] += J.T @ miss
            cost += float(miss @ miss)
        return A, g, cost

    def descend(self, x, iters=100):
        damp = 1e-3
        A, g, cost = self.normal(x)
        for _ in range(iters):
            u = 1.0 / np.sqrt(np.diag(A))                         # metres, radians and pixels: each in units of its own certainty
            step = -u * np.linalg.solve(A * np.outer(u, u) + damp * np.eye(len(x)), u * g)
            new = self.normal(x + step)
            if new[2] < cost:
                done = cost - new[2] < 1e-6 * cost
                x, (A, g, cost), damp = x + step, new, damp / 10
                if done:
                    break
            elif damp > 1e8:
                break
            else:
                damp *= 10
        return x, A

    def solve(self):
        x = self.x0
        while True:
            x, A = self.descend(x)
            miss = np.stack([m for _, m, _ in self.misses(x)])
            out = np.hypot(miss[..., 0], miss[..., 1])
            limit = WRONG * max(CORNER_PX, np.median(out[self.good]) / 1.18)      # 1.18 sigma is the median of a miss in two directions
            wrong = self.good & (out > max(limit, out[self.good].max() / 2))              # the worst first: they drag others along
            if not wrong.any():
                break
            self.good &= ~wrong
            self.good[self.good.mean(1) < 0.5] = False                    # by then it is the picture that is wrong
        u = 1.0 / np.sqrt(np.diag(A))
        cov = np.linalg.inv(A * np.outer(u, u)) * np.outer(u, u)
        miss = miss[self.good]
        # as many of the numbers as the corners themselves decide, the rest being what was known beforehand
        left = miss.size - len(x) + float(np.diag(cov) @ self.known)
        self.x = x
        self.noise = float(np.sqrt((miss ** 2).sum() / left))             # px, 1 sigma of a corner
        self.cov = cov * max(1.0, self.noise / CORNER_PX) ** 2
        return self

    def proud(self):
        """m, how far the board's corners reach to either side of a plane."""
        X = self.obj + self.x[self.PAIR:self.POSES].reshape(-1, 3)
        z = np.linalg.svd(X - X.mean(0))[2][2] @ (X - X.mean(0)).T
        return float(np.ptp(z))

    def unsure(self, s, size):
        """px, 1 sigma, rms over the picture: what may still be wrong with a
        lens once it points where it likes, which is what the walk solves."""
        q = self.x[9 * s:9 * s + 9]
        u, v = (g.ravel() for g in np.meshgrid((np.arange(12) + 0.5) / 12 * size[0], (np.arange(9) + 0.5) / 9 * size[1]))
        x, y = as_lens(q, size).ray(u, v)
        J = cv2.projectPoints(np.stack([x, y, np.ones_like(x)], 1).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), matrix(q), q[4:])[1]
        turn, lens = J[:, :3], J[:, 6:15]
        lens = lens - turn @ np.linalg.lstsq(turn, lens, rcond=None)[0]
        C = self.cov[9 * s:9 * s + 9, 9 * s:9 * s + 9]
        return float(np.sqrt(np.einsum("ij,jk,ik->", lens, C, lens) / len(u)))


def as_lens(q, size):
    """cv2's nine numbers as the repo's Lens: it counts pixels from their
    corners and cv2 from their centres."""
    fx, fy, cx, cy, k1, k2, p1, p2, k3 = (float(a) for a in q)
    return Lens(size[0], size[1], fx, fy, cx + 0.5, cy + 0.5, k1, k2, k3, p1, p2)


def pair_of(x, baseline=None):
    """The right camera's (rotation, place) in the left one's frame, the
    distance off a steel rule if it was measured."""
    R = rodrigues(x[:3])
    b = -R.T @ x[3:6]                                             # X_right = R X_left + T = R (X_left - b)
    return R, b * baseline / np.linalg.norm(b) if baseline else b


# ==================================================================== THE RIG
def calibrate(pairs, board, square, baseline=None, name="stereo", say=lambda s: None):
    """pairs: [Pair]; board: inner corners (across, down); square: m.
    baseline: m between the lenses, off a steel rule, if it was measured --
    over a metre a rule beats a sheet of paper.  Returns a StereoRig, with a
    rolling shutter unless the pictures say they are from a sensor without,
    and with the cameras' numbers if they say those."""
    seen, size = {"L": [], "R": []}, None
    for p in pairs:
        found = []
        for side, im in zip("LR", p.read()):
            size = im.shape[::-1]
            c = find_board(im, board)
            seen[side].append(c)
            found.append(side if c is not None else "-")
        say("%s  board in %s" % (p.name, " ".join(found)))
    return as_told(from_corners(seen, size, board, square, baseline, name, say), pairs[0].meta)


def adjusted(seen, size, board, square):
    """The Adjustment of all there is to see, started from the simplest lens
    that will do and from the pair that puts the right camera nearest where
    the others do.  seen: {"L": [corners, or None where the board was not
    found], "R": the same}, one entry a pair; size: (W, H)."""
    if (board[0] + board[1]) % 2 == 0:
        raise ValueError("a board of %d x %d reads the same upside down; one count has to be odd and the other even" % tuple(board))
    obj = flat(board, square)
    views = [v for v in zip(seen["L"], seen["R"]) if v[0] is not None or v[1] is not None]
    few = min(sum(v[s] is not None for v in views) for s in (0, 1))
    if few < MIN_VIEWS:
        raise ValueError("the board was found in only %d pictures of one camera; %d are needed" % (few, MIN_VIEWS))
    both = [v for v in views if v[0] is not None and v[1] is not None]
    if not both:
        raise ValueError("no pair shows the board to both cameras: stand further back with it for a few")
    lenses = [simplest([v[s] for v in views if v[s] is not None], obj, size) for s in (0, 1)]
    at = []
    for v in both:
        (r, t), (r2, t2) = (where(obj, v[s], lenses[s]) for s in (0, 1))
        R = rodrigues(r2) @ rodrigues(r).T
        at.append((R, t2 - R @ t))
    mid = np.median([T for _, T in at], 0)
    return Adjustment(views, obj, lenses, min(at, key=lambda q: np.linalg.norm(q[1] - mid)), size[1]).solve()


def as_told(rig, meta):
    """With what the pictures say of the cameras that took them."""
    return replace(rig, rolling=meta.get("sensor") not in GLOBAL_SHUTTER, cameras=tuple(meta.get("cameras", rig.cameras)))


def from_corners(seen, size, board, square, baseline=None, name="stereo", say=lambda s: None):
    """seen, size: as `adjusted` has them.  Returns a StereoRig, or says why
    not."""
    a = adjusted(seen, size, board, square)
    out = [a.unsure(s, size) for s in (0, 1)]
    for s, side in enumerate("LR"):
        say("%s: focal length %.1f px, the lens known to %.2f px over the picture" % (side, a.x[9 * s], out[s]))
    say("corners fit to %.2f px, %d of %d left out; the board is %.1f mm from flat" % (a.noise, (~a.good).sum(), a.good.size, 1e3 * a.proud()))
    rig = as_rig(a, size, baseline, name)
    if rig.bench_b[0] <= 0:
        raise ValueError("the right camera comes out on the left: the two are plugged in the other way round")
    say("right camera %.4f m from the left, from %d pairs" % (rig.B, sum(v[0] is not None and v[1] is not None for v in a.views)))
    if max(out) > ENOUGH_PX:
        raise ValueError("the %s lens is only known to %.2f px and %.1f is needed.  The corners fit to %.2f px: %s" % (
            ("left", "right")[int(np.argmax(out))], max(out), ENOUGH_PX, a.noise,
            "take more pictures of the board, closer, leaning more and further into the corners" if a.noise < 2 * CORNER_PX else
            "the board bends or moves, or the light is poor.  Stick it to something stiff and let it rest on something"))
    return rig


def as_rig(a, size, baseline=None, name="stereo"):
    G = as_movement(a.x, a.LENS, a.PAIR, baseline)
    cov = G @ a.cov[:a.PAIR, :a.PAIR] @ G.T
    sigma = TRUST * np.sqrt(np.diag(cov))
    sigma[I_W], sigma[I_B] = POSE_RAD, POSE_M
    return StereoRig(as_lens(a.x[:9], size), as_lens(a.x[9:18], size), *pair_of(a.x[a.LENS:a.PAIR], baseline), cov=cov, name=name,
                     bench_sigma=sigma, rolling=True)


def as_movement(x, LENS, PAIR, baseline):
    """How the adjustment's numbers move the rig's own twenty-one, 21 x 24."""
    G = np.zeros((NC, PAIR))
    for q, s in ((I_L, 0), (I_R, 9)):                             # cx cy s k1 k2 k3 p1 p2 out of fx fy cx cy k1 k2 p1 p2 k3
        for i, (j, k) in enumerate(((2, 1), (3, 1), (0, 1 / x[s]), (4, 1), (5, 1), (8, 1), (6, 1), (7, 1))):
            G[q.start + i, s + j] = k
    R0, b0 = pair_of(x[LENS:PAIR], baseline)
    y, z = across(b0)
    B = np.linalg.norm(b0)
    for j in range(6):
        e = np.zeros(6)
        e[j] = 1e-6
        ends = []
        for d in (e, -e):
            R, b = pair_of(x[LENS:PAIR] + d, baseline)
            b = b * B / np.linalg.norm(b)
            ends.append(np.r_[rvec(R @ R0.T), b @ y, b @ z])
        G[:5, LENS + j] = (ends[0] - ends[1]) / 2e-6
    return G
