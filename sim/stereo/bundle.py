"""One estimator for every way of recalibrating the camera in the field.

A stereo pair that has drifted still sees the truth; it just reads it
through 21 numbers that are slightly wrong (rig.NAMES).  This finds them, by
bundle adjustment (Triggs, McLauchlan, Hartley & Fitzgibbon 2000), from
whatever the pictures offer:

    one pair                   every matched point must lie on its epipolar
                               line.  Fixes pitch and roll at once.  Leaves
                               YAW open, which is the one that is a range
                               error: see below
    ...and a known distance    a point whose range the user knows, or a
                               spot from a laser ranger, closes the yaw
    ...or a few metres moved   the same still points seen from several
                               places.  Near points measure how far the
                               camera moved, because their disparity is too
                               big for a small yaw to matter; the move then
                               measures the far points, and their disparity
                               is compared with it.  No target, no known
                               distance.  This is what a robot, a drone or a
                               person walking does anyway

WHY ONE PAIR IS NOT ENOUGH.  Yaw moves every match sideways, along its own
epipolar line, and pushes points off it only by yaw * x * y: in principle
visible, in practice identical to the first-order effect of a slightly
decentred lens (p2), which also shifts x.  A solver told the lens is perfect
reports a confident yaw that is wrong.  This one carries the lens as
unknowns with priors, so the yaw it cannot see comes back with the prior's
own sigma on it.  check_bundle holds it to that.

THE STATE.  c, the movement since the bench calibration; one 6-dof pose per
frame after the first (the first is the gauge); and per point a direction
and an INVERSE range in the first frame, which stays well behaved for a
point at the horizon where a range does not (Civera, Davison & Montiel
2008).  The baseline's length is the ruler and is not estimated.

A ROLLING SHUTTER (rig.rolling) takes each line of the picture from another
place: turning at 12 degrees a second, which is a person walking, shears a
picture by seven pixels.  Both cameras read the same line at the same moment, so the
RANGE does not care, but the comparison of one pair with the next does, and
without it in the model a walk calibrates only if one stands still for every
picture (check_calibration).  So each frame then carries six more unknowns:
how far it turned and moved while it was read out (Hedborg, Forssen,
Felsberg & Ringaby 2012), held to what a hand or a vehicle can do.

THE METHOD.  Levenberg-Marquardt with the points eliminated by the Schur
complement, so the system solved is 21 + 6 (frames - 1), and 6 more a frame
for a rolling shutter, however many points there are.  c is solved in units of its own prior (c = mean + L z, L L^T the
prior's covariance), which puts radians, pixels and metres on one scale and
lets a parameter be held by giving it no variance.  The loss is Cauchy's,
its scale never below the stated noise, because a street is full of things
that move, and a robust loss alone locks onto a truck that fills the picture.

WHAT STANDS STILL is decided first, by consensus, one pair to the next
(`relative_pose`: RANSAC, Fischler & Bolles 1981), and twice.  Until the yaw is
known it shifts every inverse range alike, and hides both what is far and
what moves slowly; the first vote finds most of that shift, and the second is
taken without it.  What creeps too slowly for any two pairs to show is
thrown out after the solving, by its whole track (`steady`).

WHAT IT REPORTS.  The movement and its covariance with everything else
marginalised, and what it refused.  The covariance is the noise's alone.
With a rolling shutter the error left is about twice what it says: a turn
common to all the frames is barely seen, wanders by milliradians, and enters
squared (check_bundle 9).  On real roads it was larger than it says as well
(road_evidence.py).  CALIBRATION_FLOOR_PX is what was measured, and covers both.
"""
from dataclasses import dataclass, field

import numpy as np

from .rig import I_B, I_L, I_R, I_W, NAMES, NC, across

CAUCHY = 2.5              # loss scale, in sigmas: the textbook 2.385, rounded
MIN_POINTS = 25           # a pose has 6 unknowns and the street has traffic in it
SURE = 3.1                # sigmas: one still point in a thousand is thrown out with the moving ones
NEARER = 1.0              # 0 would give a cloud the vote of a doorstep; for check_bundle to try
ROUNDS = 5                # at most, of throwing out and solving again; two or three settle it
SCALE_TRUST = 1.2         # residuals this many times the stated noise are not noise.
                          # With hundreds of points the scale is known to a few per
                          # cent, so this is many sigmas, not a taste
SWING = np.array([5e-3] * 3 + [0.03] * 3)     # rad and m, 1 sigma of the turn and the travel
                          # while a picture is read out: 12 degrees and 1.3 metres a second
                          # for the Camera Module 2's 23 ms, which is a person walking
CALIBRATION_FLOOR_PX = 0.15   # what is left after recalibrating by moving three
                          # metres, rms over 32 road drives beyond 70 m, in a
                          # picture sharp to the pixel (0.13 after twenty metres,
                          # 0.10 without its worst drive).  The same at every point,
                          # so it does not average out.  The covariance knows only
                          # the noise and is a quarter to a half of this: quote this


# ================================================================== GEOMETRY
def skew(w):
    z = np.zeros(w.shape[:-1])
    x, y, t = w[..., 0], w[..., 1], w[..., 2]
    return np.stack([np.stack([z, -t, y], -1), np.stack([t, z, -x], -1), np.stack([-y, x, z], -1)], -2)


def expm(w):
    """Rotation matrices of rotation vectors, (..., 3) -> (..., 3, 3)."""
    w = np.asarray(w, float)
    th = np.maximum(np.linalg.norm(w, axis=-1), 1e-12)[..., None, None]
    K = skew(w)
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * (K @ K)


def _left_jacobian(w):
    """d (rotation vector on the left) / d w at w: exp(w + dw) = exp(J dw) exp(w)."""
    th, K = max(float(np.linalg.norm(w)), 1e-6), skew(np.asarray(w, float))
    return np.eye(3) + (1 - np.cos(th)) / th ** 2 * K + (th - np.sin(th)) / th ** 3 * (K @ K)


def _picture(lens, q):
    """Camera-frame points (..., 3) -> pixels (..., 2), the Jacobian in the
    point (..., 2, 3) and in the lens's rig.LENS_NAMES (..., 2, 8)."""
    iz = 1.0 / q[..., 2]
    x, y, o = q[..., 0] * iz, q[..., 1] * iz, np.zeros_like(iz)
    xd, yd = lens.distort(x, y)
    a, b, c, d = lens._ddistort(x, y)
    J = np.stack([np.stack([a * iz, b * iz, -(a * x + b * y) * iz], -1),
                  np.stack([c * iz, d * iz, -(c * x + d * y) * iz], -1)], -2)
    J = J * np.array([lens.fx, lens.fy])[:, None]
    r2 = x * x + y * y
    one = np.ones_like(iz)
    fx, fy, r4 = lens.fx, lens.fy, r2 * r2
    Jl = np.stack([np.stack([one, o, fx * xd, fx * x * r2, fx * x * r4, fx * x * r4 * r2, 2 * fx * x * y, fx * (r2 + 2 * x * x)], -1),
                   np.stack([o, one, fy * yd, fy * y * r2, fy * y * r4, fy * y * r4 * r2, fy * (r2 + 2 * y * y), 2 * fy * x * y], -1)], -2)
    return np.stack([lens.fx * xd + lens.cx, lens.fy * yd + lens.cy], -1), J, Jl


def lines(rig, obs):
    """(N,K,2): when in the readout each sighting was taken, left and right,
    -1/2 for the top line of the picture to 1/2 for the bottom one."""
    return np.nan_to_num(obs[..., [1, 3]] / rig.size[1] - 0.5)


def predict(rig, R, t, P, jac=False, swing=None, when=None):
    """Where N points land in K frames' raw pictures.

    R (K,3,3), t (K,3): the first left camera's frame to the k-th's.
    P (N,3): (a, b, rho), the point (a, b, 1) / rho in the first frame.
    swing (K,6): for a rolling shutter, how the rig turns (rad) and moves (m)
    in its own axes during one readout; when: lines().
    -> (N,K,4) of (uL, vL, uR, vR), depth sign, and with `jac` the Jacobians
    in c (N,K,4,21), in each frame's pose, and swing if given, (N,K,4,6 or
    12), and in each point (N,K,4,3).
    """
    N, K = len(P), len(R)
    rho = P[:, 2]
    r3 = rho[:, None, None]
    Q = np.einsum("kij,nj->nki", R, np.concatenate([P[:, :2], np.ones((N, 1))], 1)) + r3 * t[None]
    W, b = rig.R, rig.b
    QL, QR = Q, Q
    if swing is not None:                    # to first order: a readout turns by a degree at most
        w, v = swing[None, :, :3], swing[None, :, 3:]
        rate = -np.cross(w, Q) - r3 * v                # the rig goes one way and the scene the other
        QL, QR = Q + when[..., :1] * rate, Q + when[..., 1:] * rate
    G = np.einsum("ij,nkj->nki", W, QR - r3 * b)
    uL, JL, cL = _picture(rig.left, QL)
    uR, JR, cR = _picture(rig.right, G)
    out = np.concatenate([uL, uR], -1)
    if not jac:
        return out, Q[..., 2]
    # a pose moves on the left: Q <- exp(dphi) R d + rho (t + dt)
    one = np.broadcast_to(np.eye(3), (N, K, 3, 3))
    dQp = np.concatenate([-skew(Q - r3 * t[None]), r3[..., None] * one], -1)
    dQx = np.concatenate([np.broadcast_to(R[None, :, :, :2], (N, K, 3, 2)),
                          np.broadcast_to(t[None, :, :, None], (N, K, 3, 1))], -1)
    JR = JR @ W
    parts = []
    for J, side in ((JL, 0), (JR, 1)):
        p, x = dQp, dQx
        if swing is not None:
            s = when[..., side, None, None]
            M = one - s * skew(np.broadcast_to(w, (N, K, 3)))
            p = np.concatenate([M @ p, s * skew(Q), -s * r3[..., None] * one], -1)
            x = M @ x
            x[..., 2] -= s[..., 0] * v
        if side:
            x = x - np.outer(b, [0.0, 0.0, 1.0])
        parts.append((J @ p, J @ x))
    Jp, Jx = (np.concatenate(q, -2) for q in zip(*parts))
    Jc = np.zeros((N, K, 4, NC))
    Jc[:, :, 2:, I_W] = JR @ W.T @ (-skew(G)) @ _left_jacobian(rig.c[I_W])
    # the baseline turns and keeps its length: only what is across it moves
    bu = b / np.linalg.norm(b)
    db = (np.eye(3) - np.outer(bu, bu)) @ np.stack(across(rig.bench_b), 1)
    Jc[:, :, 2:, I_B] = (JR @ -db) * r3[..., None]
    Jc[:, :, :2, I_L] = cL
    Jc[:, :, 2:, I_R] = cR
    for q in (I_L, I_R):                     # s is relative to the bench's focal length, not the moved one's
        Jc[..., q.start + 2] /= 1.0 + rig.c[q.start + 2]
    return out, Q[..., 2], Jc, Jp, Jx


def triangulate(rig, o, floor):
    """(a, b, rho) of raw points o (N, 4) as `rig` reads them; rho not below
    floor, so a point read beyond infinity starts far away and not behind."""
    if not len(o):
        return np.zeros((0, 3))
    xl, yl, xr, _ = rig.from_raw(*o.T)
    r = np.stack([xl, yl, np.ones_like(xl)], 1) @ rig.rectification()
    return np.stack([r[:, 0] / r[:, 2], r[:, 1] / r[:, 2], np.maximum((xl - xr) / rig.B / r[:, 2], floor)], 1)


# =================================================================== THE DATA
@dataclass
class Tracks:
    """N points over K frames, in RAW pixels.  obs (N,K,4): uL, vL, uR, vR,
    NaN where not seen; sig: 1 sigma of each.  `rho`: inverse ranges known
    beforehand, 1/m along the first left camera's axis, NaN where not."""
    obs: np.ndarray
    sig: np.ndarray
    rho: np.ndarray = None
    rho_sig: np.ndarray = None

    @property
    def shape(self):
        return self.obs.shape[:2]

    def take(self, points=slice(None), frames=slice(None)):
        g = lambda a: None if a is None else a[points]
        return Tracks(self.obs[points][:, frames], self.sig[points][:, frames], g(self.rho), g(self.rho_sig))

    def known(self):
        """(rho, 1 / sigma), zeros where nothing is known."""
        if self.rho is None:
            z = np.zeros(len(self.obs))
            return z, z
        ok = np.isfinite(self.rho)
        return np.where(ok, self.rho, 0.0), np.where(ok, 1.0 / np.where(ok, self.rho_sig, 1.0), 0.0)


@dataclass
class Prior:
    """What the movement can be before looking: mean and covariance.
    drift.prior makes one, and so does the last calibration plus drift."""
    mean: np.ndarray
    cov: np.ndarray

    @classmethod
    def of(cls, **sigma):
        """Independent, zero mean: Prior.of(wx=.., cxR=..).  A name left out
        is held where the bench put it."""
        bad = set(sigma) - set(NAMES)
        if bad:
            raise KeyError("no such parameter: %s" % sorted(bad))
        return cls(np.zeros(NC), np.diag([float(sigma.get(k, 0.0)) ** 2 for k in NAMES]))

    def root(self):
        """L with L L^T = cov, for a covariance that may hold parameters."""
        s = np.sqrt(np.maximum(np.diag(self.cov), 0.0))
        n = np.where(s > 0, s, 1.0)
        w, V = np.linalg.eigh(self.cov / np.outer(n, n))
        return n[:, None] * V * np.sqrt(np.maximum(w, 0.0))


@dataclass
class Solution:
    rig: object                        # the StereoRig with the movement and its covariance on it
    R: np.ndarray
    t: np.ndarray
    P: np.ndarray
    weight: np.ndarray                 # (N,K,2) of the left's and the right's sightings, 0..1
    scale: float                       # robust residual scale, in stated sigmas (1 = as stated)
    used: np.ndarray                   # indices of the points kept
    frames: list                       # indices of the frames kept
    iterations: int
    notes: list = field(default_factory=list)
    swing: np.ndarray = None           # (K,6), if the shutter rolls: turn (rad) and travel (m) in one readout
    pull: float = 0.0                  # how far from the prior's middle it had to go, squared sigmas over all 21 numbers

    @property
    def moved(self):
        """m, how far apart the two most distant frames are."""
        C = -np.einsum("kji,kj->ki", self.R, self.t)
        return float(np.max(np.linalg.norm(C[:, None] - C[None], axis=-1)))

    def sigma_px(self, Z=100.0, n=5):
        """px, the worst 1 sigma over the middle row of the picture for
        something at range Z: what the caller compares with what it needs."""
        W, H = self.rig.size
        u = np.linspace(0.1, 0.9, n) * W
        return float(self.rig.calibration_sigma_px(u, np.full(n, H / 2.0), np.full(n, self.rig.disparity(Z))).max())


# ============================================================ STANDING STILL
def _kabsch(A, C):
    """R, t with C = R A + t for stacks of 3-point sets, (H,3,3) rows points."""
    a, c = A.mean(1, keepdims=True), C.mean(1, keepdims=True)
    U, _, Vt = np.linalg.svd(np.swapaxes(A - a, 1, 2) @ (C - c))
    D = np.broadcast_to(np.eye(3), U.shape).copy()
    D[:, 2, 2] = np.linalg.det(np.swapaxes(Vt, 1, 2) @ np.swapaxes(U, 1, 2))
    R = np.swapaxes(Vt, 1, 2) @ D @ np.swapaxes(U, 1, 2)
    return R, c[:, 0] - np.einsum("hij,hj->hi", R, a[:, 0])


def _agreement(rig, R, t, Pa, ob, sa, sb, slack, gate, swing=None, loose=0.0):
    """(H, N) squared misfit of each point under each of H motions, in
    sigmas, capped at gate^2.  A point is charged its own noise in both
    pairs, and its range's: the noise, and `slack`, the inverse range (1/m)
    by which the movement being looked for may bias every point alike.  The
    range's share moves the prediction along one line in the picture, so it
    is charged along that line and nowhere else.  loose: (N,) px, what a
    swing not in the prediction may add."""
    kw = {} if swing is None else dict(swing=swing, when=np.repeat(lines(rig, ob)[:, None], len(R), 1))
    p, z = (np.swapaxes(q, 0, 1) for q in predict(rig, R, t, Pa, **kw))
    f = rig.f
    srho = np.sqrt((sa[:, 0] ** 2 + sa[:, 2] ** 2) / (f * rig.B) ** 2 + slack ** 2)
    P2 = Pa.copy()
    P2[:, 2] += srho
    g = np.swapaxes(predict(rig, R, t, P2, **kw)[0], 0, 1) - p   # what 1 sigma of range does
    g[..., 2] += srho * rig.B * f                          # the same bias is in the second pair's own disparity
    r = p - ob[None]
    iv = 1.0 / (sa ** 2 + sb ** 2 + np.broadcast_to(loose, len(ob))[:, None] ** 2)[None]
    rr, rg, gg = (r * r * iv).sum(-1), (r * g * iv).sum(-1), (g * g * iv).sum(-1)
    m = rr - rg ** 2 / (1.0 + gg)                          # Sherman-Morrison: r^T (V + g g^T)^-1 r
    # a wild hypothesis puts points at infinity, where this is the difference of two huge numbers
    return np.where((z > 1e-3) & (rr < 1e8), np.clip(np.nan_to_num(m, nan=np.inf), 0.0, gate ** 2), gate ** 2)


def _polish(rig, R, t, Pa, ob, s, w, swing, bias, slack, iters=2):
    """Gauss-Newton on one pose, on its swing if the shutter rolls, and on the
    bias every inverse range shares, over the points weighted w.  Points are
    held.  Returns the four and the bias's 1 sigma."""
    shift = np.array([0.0, 0.0, rig.f * rig.B, 0.0])    # the same bias is in the second pair's own disparity
    held = np.append(SWING if swing is not None else [], max(slack, 1e-12))
    x = np.append(swing if swing is not None else [], bias)
    for _ in range(iters):
        P = Pa.copy()
        P[:, 2] += x[-1]
        kw = {} if swing is None else dict(swing=x[None, :6], when=lines(rig, ob)[:, None])
        p, _, _, Jp, Jx = predict(rig, R[None], t[None], P, jac=True, **kw)
        J = np.concatenate([Jp[:, 0], (Jx[:, 0, :, 2] + shift)[..., None]], -1)
        q = w[:, None] / s
        J = np.concatenate([(J * q[..., None]).reshape(-1, J.shape[-1]), np.eye(J.shape[-1])[6:] / held[:, None]])
        r = np.concatenate([((p[:, 0] + x[-1] * shift - ob) * q).ravel(), x / held])
        d = -np.linalg.lstsq(J, r, rcond=None)[0]
        R, t, x = expm(d[:3]) @ R, t + d[3:6], x + d[6:]
    sigma = float(np.sqrt(np.linalg.pinv(J.T @ J)[-1, -1]))
    return R, t, None if swing is None else x[:6], float(x[-1]), sigma


@dataclass
class Link:
    """What took one pair to the next."""
    R: np.ndarray
    t: np.ndarray
    agree: np.ndarray                  # which points went along
    share: float                       # of the votes, 0..1
    bias: float                        # 1/m, what every inverse range is short of
    sigma: float                       # 1/m, of the bias
    swing: np.ndarray                  # how much more the second pair swung than the first, if the shutter rolls


def relative_pose(rig, oa, ob, sa, sb, rng, slack=0.0, hypotheses=200, rounds=(8, 3, 3, 1, 1), gate=4.0):
    """The motion most points agree on between two pairs: RANSAC with local
    optimisation (Chum, Matas & Kittler 2003).

    A hypothesis is the rigid motion of three points' positions.  The best
    are polished on the points that agree with them, fewer of them each round
    (preemptively: Nister 2005), together with the
    bias (1 sigma `slack`, 1/m) that every inverse range shares while the yaw
    is not known: two pairs are enough to see most of it, and only with it
    out of the way does a point that moves look different from one that is
    not where it was thought to be.  The answer is the one with the lowest
    truncated misfit a vote (MSAC, Torr & Zisserman 2000).

    A point votes by how well its range is known.  Clouds are most of the
    corners in many a view, they drift together, and a turn of the camera
    explains them perfectly: with one vote each they outvoted the street
    under them, and they did as long as a vote asked only that a point be
    surely nearer than infinity, which a cloud at a kilometre is.

    Returns a Link, or None if too few points could vote.
    """
    idx = np.where(np.isfinite(oa).all(1) & np.isfinite(ob).all(1))[0]
    if len(idx) < MIN_POINTS:
        return None
    Pa, Pb = triangulate(rig, oa[idx], 1e-6), triangulate(rig, ob[idx], 1e-6)
    ahead = (Pa[:, 2] > 2e-6) & (Pb[:, 2] > 2e-6)
    idx, Pa, Pb = idx[ahead], Pa[ahead], Pb[ahead]
    if len(idx) < MIN_POINTS:
        return None
    C, sA, sC = ob[idx], sa[idx], sb[idx]
    X = lambda P: np.concatenate([P[:, :2], np.ones((len(P), 1))], 1) / P[:, 2:]
    noise = np.hypot(sA[:, 0], sA[:, 2]) / (rig.f * rig.B)
    # half a vote where the noise is a tenth of the inverse range, or the bias's one sigma all of it
    votes = lambda bias, sigma: 1.0 / (1.0 + NEARER * (sigma ** 2 + (10.0 * noise) ** 2) / np.maximum(Pa[:, 2] + bias, 1e-7) ** 2)
    # three different points a time, each as likely as its vote (Efraimidis & Spirakis 2006)
    pick = np.argsort(np.log(rng.random((hypotheses, len(idx)))) / votes(0.0, slack), axis=1)[:, -3:]
    R, t = _kabsch(X(Pa)[pick], X(Pb)[pick])
    ok = np.isfinite(t).all(1)
    R, t = R[ok], t[ok]
    # a swing shifts a line by its distance from the middle one; once the
    # difference between the two pairs' is solved, what is left is the first
    # one's own, over the lines a point has gone up or down
    free = still = np.zeros(len(C))
    if rig.rolling:
        up = lines(rig, np.stack([oa[idx], C]))[..., 0]
        free, still = rig.f * SWING[0] * np.abs(up[1]), rig.f * SWING[0] * np.abs(up[1] - up[0])
    m = _agreement(rig, R, t, Pa, C, sA, sC, slack, gate, None, free)
    s = np.sqrt(sA ** 2 + sC ** 2 + still[:, None] ** 2)
    vote = votes(0.0, slack)
    left = [(m[h] @ vote, R[h], t[h], np.zeros(6) if rig.rolling else None, 0.0, slack, m[h], vote) for h in range(len(R))]
    for n in rounds:
        polished = []
        for _, Rh, th, sw, bias, _, mh, vote in sorted(left, key=lambda q: q[0])[:n]:
            Rh, th, sw, bias, sigma = _polish(rig, Rh, th, Pa, C, s, (mh < gate ** 2) * np.sqrt(vote / (1.0 + mh)), sw, bias, slack)
            mh = _agreement(rig, Rh[None], th[None], Pa + [0.0, 0.0, bias], C - [0.0, 0.0, bias * rig.f * rig.B, 0.0],
                            sA, sC, sigma, gate, None if sw is None else sw[None], still)[0]
            vote = votes(bias, sigma)
            polished.append((mh @ vote / vote.sum(), Rh, th, sw, bias, sigma, mh, vote))
        left = polished
    _, Rh, th, sw, bias, sigma, mh, vote = left[0]
    agree = np.zeros(len(oa), bool)
    agree[idx[mh < gate ** 2]] = True
    return Link(Rh, th, agree, float(vote[mh < gate ** 2].sum() / vote.sum()), bias, sigma, sw)


def _biased(rig, prior, bias):
    """The rig whose inverse ranges at the middle of the picture are larger
    by `bias` (1/m): the likeliest of all the movements that do that.  And
    the prior's 1 sigma of it."""
    W, H = rig.size
    G = rig.disparity_gradient(W / 2.0, H / 2.0, rig.disparity(100.0)) / (rig.f * rig.B)
    var = float(G @ prior.cov @ G)
    return rig.moved(rig.c + prior.cov @ G * bias / var, rig.cov) if bias else rig, np.sqrt(var)


def _middle(x, w):
    """Weighted median."""
    o = np.argsort(x)
    return float(x[o][np.searchsorted(np.cumsum(w[o]), 0.5 * np.sum(w))])


# =================================================================== SOLVING
def solve(tr, rig, prior, R0, t0, P0, swing=None, max_iter=100):
    """Levenberg-Marquardt from (rig, R0, t0, P0, swing).  Returns a Solution
    over all of `tr`; choosing what goes in is calibrate()'s."""
    N, K = tr.shape
    seen = np.isfinite(tr.obs)
    O = np.where(seen, tr.obs, 0.0)
    iw = np.where(seen, 1.0 / np.where(seen, tr.sig, 1.0), 0.0)
    pairs = seen[..., [0, 2]]
    root = prior.root()
    rho_k, iw_k = tr.known()
    R, t, P = np.array(R0), np.array(t0), np.array(P0)
    z = np.linalg.lstsq(root, rig.c - prior.mean, rcond=None)[0]
    at = lambda z: rig.moved(prior.mean + root @ z)
    # each frame's pose, and its swing if the shutter rolls and there is another frame to see it in
    rolls = rig.rolling and K > 1
    F = 12 if rolls else 6
    when = lines(rig, O) if rolls else None
    S = np.zeros((K, 6)) if swing is None else np.array(swing)
    see = lambda z, R, t, P, S, jac=False: predict(at(z), R, t, P, jac, **(dict(swing=S, when=when) if rolls else {}))
    D = NC + F * K
    kept = np.r_[0:NC, NC + 6:D]              # the first frame's pose is where everything is measured from
    lam, s = 1e-4, 3.0

    def residual(z, R, t, P, S):
        p, depth = see(z, R, t, P, S)
        r = (p - O) * iw
        r2 = np.stack([(r[..., :2] ** 2).sum(-1), (r[..., 2:] ** 2).sum(-1)], -1)
        return r2 + 1e6 * ((depth <= 0.02) & (iw[..., 0] > 0))[..., None]

    def cost(z, R, t, P, S, s):
        C = (CAUCHY * s) ** 2
        return float((C * np.log1p(residual(z, R, t, P, S) / C)).sum() + z @ z + ((P[:, 2] - rho_k) ** 2 * iw_k ** 2).sum()
                     + ((S / SWING) ** 2).sum())

    for it in range(max_iter):
        p, _, Jc, Jp, Jx = see(z, R, t, P, S, jac=True)
        r2 = residual(z, R, t, P, S)
        # the residuals' own scale, by the median (1.386 is chi-square-2's);
        # never below the stated noise, and never rising, which would let
        # what was thrown out back in
        s_was, s = s, max(1.0, min(s, float(np.sqrt(np.median(r2[pairs]) / 1.386))))
        w = 1.0 / (1.0 + r2 / (CAUCHY * s) ** 2)
        sw = np.sqrt(np.repeat(w, 2, axis=-1)) * iw
        r = (p - O) * sw
        Jc, Jp, Jx = (Jc @ root) * sw[..., None], Jp * sw[..., None], Jx * sw[..., None]
        H, g = np.zeros((D, D)), np.zeros(D)
        H[:NC, :NC] = np.einsum("nkai,nkaj->ij", Jc, Jc) + np.eye(NC)
        g[:NC] = np.einsum("nkai,nka->i", Jc, r) + z
        Hpp = np.einsum("nkai,nkaj->kij", Jp, Jp)
        Hcp = np.einsum("nkai,nkaj->kij", Jc, Jp)
        gp = np.einsum("nkai,nka->ki", Jp, r)
        for k in range(K):
            q = slice(NC + F * k, NC + F * (k + 1))
            H[q, q], H[:NC, q], H[q, :NC], g[q] = Hpp[k], Hcp[k], Hcp[k].T, gp[k]
            if rolls:
                i = np.arange(q.start + 6, q.stop)
                H[i, i] += SWING ** -2
                g[i] += S[k] * SWING ** -2
        Hxx = np.einsum("nkai,nkaj->nij", Jx, Jx)
        gx = np.einsum("nkai,nka->ni", Jx, r)
        Hxx[:, 2, 2] += iw_k ** 2
        gx[:, 2] += iw_k ** 2 * (P[:, 2] - rho_k)
        E = np.zeros((N, D, 3))
        E[:, :NC] = np.einsum("nkai,nkaj->nij", Jc, Jx)
        E[:, NC:] = np.einsum("nkai,nkaj->nkij", Jp, Jx).reshape(N, F * K, 3)
        H, g, E = H[np.ix_(kept, kept)], g[kept], E[:, kept]
        F0 = cost(z, R, t, P, S, s)
        better = False
        for _ in range(10):
            damp = lam * np.einsum("nii->ni", Hxx) + 1e-9
            iH = np.linalg.inv(Hxx + damp[:, :, None] * np.eye(3))
            EH = E @ iH
            A = H + np.diag(lam * np.diag(H)) - np.tensordot(EH, E, ((0, 2), (0, 2)))
            dy = -np.linalg.solve(A, g - np.einsum("nia,na->i", EH, gx))
            dx = -np.einsum("nij,nj->ni", iH, gx + np.einsum("nia,i->na", E, dy))
            dp = np.concatenate([np.zeros(6), dy[NC:]]).reshape(K, F)
            new = z + dy[:NC], expm(dp[:, :3]) @ R, t + dp[:, 3:6], P + dx, S + dp[:, 6:] if rolls else S
            F1 = cost(*new, s)
            if F1 < F0:
                better = True
                break
            lam *= 6.0
        if not better:
            break
        z, R, t, P, S = new
        lam = max(lam / 6.0, 1e-9)
        if s == s_was and F0 - F1 < 1e-3:       # of one chi-square: nothing is a tenth of its sigma away
            break
    iH = np.linalg.inv(Hxx + 1e-9 * np.eye(3))
    V = np.linalg.inv(H - np.tensordot(E @ iH, E, ((0, 2), (0, 2))))[:NC, :NC]
    w = 1.0 / (1.0 + residual(z, R, t, P, S) / (CAUCHY * s) ** 2) * pairs
    done = rig.moved(prior.mean + root @ z, root @ V @ root.T * s * s)
    return Solution(done, R, t, P, w, s, np.arange(N), list(range(K)), it + 1, swing=S if rolls else None, pull=float(z @ z))


def chi_square(dof, sure=SURE):
    """What a sum of `dof` squared unit normals stays under, at `sure` sigmas
    (Wilson & Hilferty 1931)."""
    q = 2.0 / (9.0 * dof)
    return dof * (1 - q + sure * np.sqrt(q)) ** 3


def steady(tr, sol, sure=SURE):
    """Which points stayed where they were over every sighting at once.

    A car creeping along at a hundred metres moves less between two pairs
    than the noise lets anyone see, passes every pairwise test, and drags the
    answer a little each time.  Over the whole run it has gone metres.  The
    squared residuals of a still point add up to chi-square with one degree
    for every reading beyond the three that place it; this is that test."""
    p, _ = predict(sol.rig, sol.R, sol.t, sol.P, swing=sol.swing, when=lines(sol.rig, tr.obs))
    r2 = ((p - tr.obs) / tr.sig) ** 2
    dof = np.maximum(np.isfinite(r2).sum((1, 2)) - 3, 1)
    return np.nansum(r2, (1, 2)) < chi_square(dof, sure) * sol.scale ** 2


def calibrate(tr, rig, prior, seed=0, min_inlier=0.5):
    """The whole job: decide what is standing still, chain the frames, solve.

    `rig`: the best belief so far, which is where the solving starts; the
    prior is about the movement since the bench, not since `rig`.

    A frame joins only if it shares enough still points with the one before;
    where the chain breaks (a sharp turn, a truck filling the view), the
    longest unbroken run of frames is what is solved, and `notes` says so.
    `min_inlier`: below half agreeing, the majority is not the ground.
    """
    rng = np.random.default_rng(seed)
    N, K = tr.shape
    notes, runs, links = [], [[0]], {}
    if K > 1:
        # pitch and roll first, from the fullest pair on its own: with the rows
        # out of line no motion explains anything, and everyone is outvoted
        k = int(np.argmax(np.isfinite(tr.obs).all(2).sum(0)))
        one = np.isfinite(tr.obs[:, k]).all(1)
        if one.sum() >= MIN_POINTS:
            o = tr.obs[one, k]
            rig = solve(Tracks(tr.obs[one][:, [k]], tr.sig[one][:, [k]]), rig, prior, np.eye(3)[None], np.zeros((1, 3)),
                        triangulate(rig, o, 1e-5)).rig
    link = lambda rig, slack: [None] + [relative_pose(rig, tr.obs[:, k - 1], tr.obs[:, k], tr.sig[:, k - 1], tr.sig[:, k], rng, slack)
                                        for k in range(1, K)]
    # Twice.  At first the yaw may bias every inverse range by the prior's
    # `slack`, and what is far cannot be told from what is at infinity, nor what
    # moves slowly from what is misplaced.  Each pair sees most of that bias, it is
    # the same in all of them, and with it taken out the second vote is a sharp one
    _, slack = _biased(rig, prior, 0.0)
    all_ = link(rig, slack)
    seen = [q for q in all_ if q is not None]
    if seen:
        bias, sigma = np.array([q.bias for q in seen]), np.array([q.sigma for q in seen])
        w = sigma ** -2.0
        mid = _middle(bias, w)
        slack = max(_middle(sigma, w), 1.4826 * _middle(np.abs(bias - mid), w))
        rig = _biased(rig, prior, mid)[0]
        all_ = link(rig, slack)
    for k in range(1, K):
        got = all_[k]
        n_in = 0 if got is None else int(got.agree.sum())
        if n_in < MIN_POINTS or got.share < min_inlier:
            notes.append("frames %d-%d: %s" % (k - 1, k, "too few shared points" if got is None else "%d points, %.0f%% of the votes, agree on one motion"
                                               % (n_in, 100 * got.share)))
            runs.append([k])
            continue
        links[k] = got
        runs[-1].append(k)
    frames = max(runs, key=len)
    if len(runs) > 1:
        notes.append("solved over frames %d to %d of %d" % (frames[0], frames[-1], K))
    # poses along the run, and each point's place from the first pair that saw it
    R, t, swing = [np.eye(3)], [np.zeros(3)], [np.zeros(6)]
    for k in frames[1:]:
        q = links[k]
        R.append(q.R @ R[-1])
        t.append(q.R @ t[-1] + q.t)
        swing.append(swing[-1] + q.swing if rig.rolling else swing[-1])
    swing = np.array(swing) - np.mean(swing, 0)      # only their differences were seen
    P = np.full((N, 3), np.nan)
    votes, moving = np.zeros(N, int), np.zeros(N, int)
    for j, k in enumerate(frames):
        o = tr.obs[:, k]
        new = np.isnan(P[:, 2]) & np.isfinite(o).all(1)
        X = triangulate(rig, o[new], 1e-5)
        X = np.concatenate([X[:, :2], np.ones((len(X), 1))], 1) / X[:, 2:]
        X = (X - t[j]) @ R[j]
        X[X[:, 2] < 0.1] = np.nan
        P[new] = np.stack([X[:, 0] / X[:, 2], X[:, 1] / X[:, 2], 1.0 / X[:, 2]], 1)
        if j:
            both = np.isfinite(tr.obs[:, k - 1]).all(1) & np.isfinite(o).all(1)
            votes += both
            moving += both & ~links[k].agree
    use = np.isfinite(P).all(1) & (moving * 2 <= votes)
    if len(frames) > 1:
        use &= np.isfinite(tr.obs[:, frames, 0]).sum(1) >= 2
    if use.sum() < MIN_POINTS:
        raise ValueError("only %d points to calibrate on: %s" % (use.sum(), "; ".join(notes) or "too little texture"))
    use = np.where(use)[0]
    sol = solve(tr.take(use, frames), rig, prior, np.array(R), np.array(t), P[use], swing)
    first = len(use)
    for _ in range(ROUNDS if len(frames) > 1 else 0):
        ok = steady(tr.take(use, frames), sol)
        if ok.all():
            break
        use = use[ok]
        seen = np.isfinite(tr.obs[use][:, frames, 0]).sum(0)
        if len(use) < min_inlier * first or seen.min() < 6:
            raise ValueError("only %d of %d points keep to one place over the whole run: something is moving that is not "
                             "allowed for, a loose lens or two cameras out of step" % (len(use), first))
        sol = solve(tr.take(use, frames), sol.rig, prior, sol.R, sol.t, sol.P[ok], sol.swing)
    sol.used, sol.frames, sol.notes = use, frames, notes
    return sol
