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
cameras.  Then 5 mm does no harm, nor a printer that stretches one way.

NOR IS IT THE SAME TWICE, held by one side and then by the other.  Half a
millimetre of that and the adjustment was not sure of a lens however many
pictures it had.  So each view has its own bend, on top of the shape they all
share.

A HAND IS NEVER STILL.  A Pi camera reads its lines out one after another, and
a board held free in two hands goes on by a pixel or three between the first
and the last.  So how it was turning and going in each view is solved for too.

HOW MUCH THE HANDS AND THE BOARD GAVE comes out of the pictures themselves, and
a steady board on a stand is paid for it with fewer of them.

PIXELS ARE SQUARE, and are held to it.  A picture that is stretched from top to
bottom is what a sinking board looks like, and the walk has no number for one:
with the height left free it vouched for calibrations it could not mend.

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

from batline.rig.lens import Lens, rodrigues, rvec, skew

from .. import match
from ..rig import I_B, I_L, I_R, I_W, NC, StereoRig, across

GLOBAL_SHUTTER = ("imx296", "ov9281", "ov7251")      # the ones sold for the Pi; every other camera for it rolls
MIN_VIEWS = 6             # Zhang's method needs 3; the rest pay for the distortion and the board's shape
SMALL = 410               # px across: large enough to find a board on that fills a third of the picture, and thirty times quicker
CORNER_PX = 0.1           # 1 sigma of a corner on a real picture, until the fit says it is worse
PIXELS = 1e-4             # of how much taller than wide a pixel is.  OpenCV's photographs say 0.0003 and -0.0004, give or take 0.0002
HAND_RAD, HAND_M = 2e-3, 1e-3     # of how far the board has turned and gone, each way, between the first line read out and the last,
                          # in hands that do not even try.  How steady they were comes out of the pictures
GIVE_M = 3e-3             # of how much the board is bent more in one view than in the next, middle to edge, if it is only a sheet of card.  How
                          # much it did comes out as well
BOW_M, PRINT_M = 5e-3, 5e-4       # of where a corner is on the board: off its plane, and along it, where a printer is out by up to a
                          # third of a percent
RULE_M = 5e-4             # of a length read off a steel rule
WRONG = 5.0               # sigmas out, and a corner is not where it was said to be: one good one in 270,000
ENOUGH_PX = 0.7           # rms over the picture, what may still be wrong with a lens that is free to point where it likes.
                          # Up to here 209 of 210 walks came under the budget's 0.15 px and the other to 0.158; beyond it 6 of 110
                          # did not (check_bench tries it again)
TRUST = 3.0               # times the adjustment's own standard deviations, for what no simulation has thought of
POSE_RAD, POSE_M = 5e-3, 5e-3     # 1 sigma allowed the pair's pose from a sheet two metres away:
                          # far more than it takes (check_field), and all that `walk` needs


class Mismeasured(ValueError):
    """What was read off the rule cannot be right.  The pictures will do."""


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
    view where the board was and how it went on moving while the picture was
    read out.  Levenberg-Marquardt on the normal equations, and again without
    the corners that turn out to be wrong."""
    LENS, PAIR = 18, 24                                           # the lenses end here, and the pair's pose here
    VIEW = 15                                                     # numbers a view: the board's turn and place when it was half read out, how both
                                                                  # were changing, and three ways it was bent more than usual

    def __init__(self, views, obj, lenses, pair, H):
        """views: [(corners in the left picture, in the right one)], either
        None; lenses, pair: where to start, the pair as (R, T) with
        X_right = R X_left + T."""
        self.H, self.obj, self.views = H, obj - obj.mean(0), views
        self.seen = [(i, s) for i, v in enumerate(views) for s in (0, 1) if v[s] is not None]
        a, b = self.obj[:, :2].T / np.abs(self.obj[:, 0]).max()
        one = np.stack([np.ones_like(a), a, b], 1)                # a bend is what is left of a parabola when it has been laid flat
        self.ways = np.stack([w - one @ np.linalg.lstsq(one, w, rcond=None)[0] for w in (a * a, a * b, b * b)], 1)
        R, T = pair
        poses = []
        for v in views:
            s = 0 if v[0] is not None else 1                      # in the frame of the one that sees it, the left one's if both do
            poses.append(np.concatenate([*where(self.obj, v[s], lenses[s]), np.zeros(9)]))
        n = 3 * len(obj)
        self.POSES = self.PAIR + n
        self.x0 = np.concatenate([*lenses, rvec(R), T, np.zeros(n), *poses])
        f = self.x0[0]
        sigma = [*[f, f, f, f, 1, 1, 0.1, 0.1, 1] * 2, 1, 1, 1, 10, 10, 10,                   # of what is known beforehand.  Next to nothing;
                 *[PRINT_M, PRINT_M, BOW_M] * len(obj), *([1e3] * 6 + [HAND_RAD] * 3 + [HAND_M] * 3 + [GIVE_M] * 3) * len(views)]      # what a sheet and a hand can do
        self.known = np.diag(1.0 / np.array(sigma) ** 2)
        for k in (0, 9):                                          # and that pixels are square
            self.known[k:k + 2, k:k + 2] += np.array([[1, -1], [-1, 1]]) / (PIXELS * f) ** 2
        self.good = np.ones((len(self.seen), len(obj)), bool)     # the corners believed, picture by picture
        self.noise, self.hand, self.give = CORNER_PX, HAND_M, GIVE_M          # 1 sigma, as believed so far: px, of a corner; m, of how far the board
                                                                  # went, each way, in a read-out; m, of how much it bent from view to view

    def misses(self, x):
        """For each picture: (what it moves, the corners' misses px (2N,), their
        derivatives)."""
        flat = self.obj + x[self.PAIR:self.POSES].reshape(-1, 3)
        N, k = len(flat), np.arange(len(flat))
        for i, s in self.seen:
            p = self.POSES + self.VIEW * i
            r, t, turn, go, bend = x[p:p + self.VIEW].reshape(5, 3)
            R, dR = cv2.Rodrigues(r)
            X = flat.copy()
            X[:, 2] += self.ways @ bend
            when = (self.views[i][s][:, 1] / self.H - 0.5)[:, None, None]            # of a read-out, that each corner's line was read
            on = np.eye(3) + when * skew(turn)
            Y = X @ R.T
            at = (on @ Y[:, :, None])[..., 0] + t + when[:, 0] * go
            both = s and self.views[i][0] is not None
            pair = (x[self.LENS:self.LENS + 3], x[self.LENS + 3:self.PAIR]) if both else (np.zeros(3), np.zeros(3))
            q = x[9 * s:9 * s + 9]
            px, J = cv2.projectPoints(at.reshape(-1, 1, 3), *pair, matrix(q), q[4:])
            J = J.reshape(N, 2, 15)
            by_at = J[:, :, 3:6] @ rodrigues(pair[0])
            by_turn = on @ np.moveaxis(X @ dR.reshape(3, 3, 3).transpose(0, 2, 1), 0, -1)
            by_go = when * by_at
            by_board, by_x = np.zeros((N, 2, N, 3)), by_at @ on @ R
            by_board[k, :, k] = by_x
            Y = np.cross(np.eye(3)[None], Y[:, None])                                # column j is axis j x Y, row by row
            parts = [(9 * s, J[:, :, 6:]), (self.PAIR, by_board.reshape(N, 2, -1)),
                     (p, np.concatenate([by_at @ by_turn, by_at, by_go @ Y.transpose(0, 2, 1), by_go, by_x[:, :, 2:] * self.ways[:, None]], 2))]
            if both:
                parts.append((self.LENS, J[:, :, :6]))
            yield (np.concatenate([np.arange(a, a + D.shape[2]) for a, D in parts]), px.reshape(-1, 2) - self.views[i][s],
                   np.concatenate([D for _, D in parts], 2).reshape(2 * N, -1))

    def normal(self, x):
        d = x - self.x0
        A, g = self.known.copy(), self.known @ d
        cost = float(d @ g)
        for good, (i, miss, J) in zip(self.good, self.misses(x)):
            miss, J = miss[good].ravel() / self.noise, J[np.repeat(good, 2)] / self.noise
            A[np.ix_(i, i)] += J.T @ J
            g[i] += J.T @ miss
            cost += float(miss @ miss)
        return A, g, cost

    def descend(self, x, enough, iters=100):
        """Down to where a step gains less than that part of what is left."""
        damp = 1e-5
        A, g, cost = self.normal(x)
        for _ in range(iters):
            u = 1.0 / np.sqrt(np.diag(A))                         # metres, radians and pixels: each in units of its own certainty
            step = -u * np.linalg.solve(A * np.outer(u, u) + damp * np.eye(len(x)), u * g)
            new = self.normal(x + step)
            if new[2] < cost:
                done = cost - new[2] < enough * cost
                x, (A, g, cost), damp = x + step, new, damp / 10
                if done:
                    break
            elif damp > 1e8:
                break
            else:
                damp *= 10
        return x, A

    def solve(self, rounds=30):
        """Until every corner believed is one of the rest's kind, and corners,
        hands and board are taken to be as steady as makes what was seen
        likeliest (MacKay 1992): the size of what was left over, or of the
        motions, over how many of them there was anything to be seen of."""
        at = np.arange(self.POSES, len(self.x0)).reshape(-1, self.VIEW)
        x, kinds, enough = self.x0, {"hand": (at[:, 6:12].ravel(), HAND_M), "give": (at[:, 12:].ravel(), GIVE_M)}, 0.1
        for _ in range(rounds):
            x, A = self.descend(x, enough)
            u = 1.0 / np.sqrt(np.diag(A))
            cov = np.linalg.inv(A * np.outer(u, u)) * np.outer(u, u)
            miss = np.stack([m for _, m, _ in self.misses(x)])
            out = np.hypot(miss[..., 0], miss[..., 1])
            limit = WRONG * max(CORNER_PX, np.median(out[self.good]) / 1.18)      # 1.18 sigma is the median of a miss in two directions
            wrong = self.good & (out > max(limit, out[self.good].max() / 2))              # the worst first: they drag others along
            if wrong.any():
                self.good &= ~wrong
                self.good[self.good.mean(1) < 0.5] = False                # by then it is the picture that is wrong
                continue
            told = 1 - (cov * self.known).sum(1)                         # how much of each number the corners say, the rest was known beforehand
            self.fit = float(np.sqrt((out[self.good] ** 2).sum() / (2 * self.good.sum() - told.sum())))
            new = dict(noise=max(CORNER_PX, self.fit))
            for name, (i, most) in kinds.items():
                k = np.sqrt((self.known[i, i] * x[i] ** 2).sum() / max(1.0, told[i].sum()))
                new[name] = min(max(k * getattr(self, name), most / 30), most)
            if sum(abs(np.log(v / getattr(self, name))) for name, v in new.items()) < 0.1:
                if enough < 1e-3:
                    break
                enough = 1e-6                                 # all but there: now properly
            for name, (i, _) in kinds.items():
                self.known[i, i] *= (getattr(self, name) / new[name]) ** 2
            self.__dict__.update(new)
        self.x, self.cov = x, cov
        return self

    def proud(self):
        """m, how far the board's corners reach to either side of a plane."""
        X = self.obj + self.x[self.PAIR:self.POSES].reshape(-1, 3)
        z = np.linalg.svd(X - X.mean(0))[2][2] @ (X - X.mean(0)).T
        return float(np.ptp(z))

    def apart(self):
        """m between the lenses going by the size of the squares, and its 1
        sigma."""
        T = self.x[self.LENS + 3:self.PAIR]
        b = np.linalg.norm(T)
        C = self.cov[self.LENS + 3:self.PAIR, self.LENS + 3:self.PAIR]
        return float(b), float(np.sqrt(T @ C @ T) / b)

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
    say("corners fit to %.2f px, %d of %d left out; the board is %.1f mm from flat, give or take %.1f from view to view" % (
        a.fit, (~a.good).sum(), a.good.size, 1e3 * a.proud(), 1e3 * a.give))
    rig = as_rig(a, size, baseline, name)
    if rig.bench_b[0] <= 0:
        raise ValueError("the right camera comes out on the left: the two are plugged in the other way round")
    say("right camera %.4f m from the left, from %d pairs" % (rig.B, sum(v[0] is not None and v[1] is not None for v in a.views)))
    if max(out) > ENOUGH_PX:
        raise ValueError("the %s lens is only known to %.2f px and %.1f is needed.  The corners fit to %.2f px: %s" % (
            ("left", "right")[int(np.argmax(out))], max(out), ENOUGH_PX, a.fit,
            "take more pictures of the board, closer, leaning more and further into the corners" if a.fit < 2 * CORNER_PX else
            "they are hard to read.  It wants better light, and a board that stays about flat"))
    own, sure = a.apart()
    if baseline and abs(own / baseline - 1) > TRUST * np.linalg.norm([sure / own, RULE_M / baseline, RULE_M / (5 * square), PRINT_M / (5 * square)]):
        raise Mismeasured("the rule says %.0f mm between the lenses, and the board, if its squares are %.4g mm, says %.0f.  Measure both again; the pictures are good" % (
            1e3 * baseline, 1e3 * square, 1e3 * own))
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
