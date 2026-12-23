"""From a run of stereo pairs to the tracks bundle.calibrate solves on.

Corners in the left picture are followed from pair to pair (pyramidal
Lucas-Kanade, Bouguet 2000) and matched across to the right picture in each.
All of that happens on rectified pictures, where a match is a search along a
row; what is handed on is RAW pixels (rig.to_raw), so the solver works from
what the sensors saw and not from what the last calibration made of it.

A POINT IS WHERE IT WAS FIRST SEEN.  Followed from each picture to the next,
a point drifts: a tenth of a pixel a step, adding up (check_calibration
measures it), and drift that adds up looks like motion.  So the follower
only says roughly where; the place is then found again by aligning with the
picture the point was first seen in, enlarged by the ratio of its two
disparities, which is exactly how much nearer it has come.

A TURN MOVES THE PICTURE FURTHER THAN THE FOLLOWER CAN SEE.  A few degrees
between pairs is hundreds of pixels, so each step starts from where the
rotation puts every point: from the gyro when there is one (`turns`), and
otherwise from a homography voted by ORB features at quarter size.  On the
road footage this is what the sharp corners needed.
"""
import cv2
import numpy as np

from . import bundle, match
from .bundle import Tracks

FOLLOW_SIGMA_PX = 0.20    # 1 sigma of a followed left point between pairs, read
                          # where it matters for telling what moves: off the 95%
                          # point of what solving leaves.  On 39 road drives
                          # (road_evidence.py) that is 0.13 typically and 0.16 at
                          # worst, and for a match 0.16 and 0.19; this covers all
                          # of them.  Half the readings are within a third of it,
                          # and rendered pictures leave a quarter: the rest is a
                          # real patch changing its looks
REGROW = 1.4              # how much larger or smaller than its anchor a point may
                          # look before it is given a new one: past this the
                          # two windows no longer hold the same patch
STEREO_FLOOR_PX = 0.20    # what a match is never believed better than, likewise.
                          # In a picture softer than one pixel both are larger,
                          # and the solver's `scale` says so


def _orb(im, scale, n):
    """ORB features (Rublee, Rabaud, Konolige & Bradski 2011) of a picture at
    1/scale size, clear of the edges of what the camera saw."""
    small = match.shrink(im, scale)
    seen = match.whole(im, 8 * scale)[scale // 2::scale, scale // 2::scale][:small.shape[0], :small.shape[1]]
    return cv2.ORB_create(n, fastThreshold=8).detectAndCompute(small, seen.astype(np.uint8) * 255)


def _turn_guess(a, b, scale=4):
    """3x3 homography (full-size cv2 pixels) from picture a to b, voted by
    ORB features at 1/scale size, or None."""
    (ka, da), (kb, db) = _orb(a, scale, 1500), _orb(b, scale, 1500)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 20:
        return None
    pa = np.float32([ka[q.queryIdx].pt for q in m])
    pb = np.float32([kb[q.trainIdx].pt for q in m])
    H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 6.0)
    if H is None or inl.sum() < 15:
        return None
    S = np.diag([scale, scale, 1.0])
    return S @ H @ np.linalg.inv(S)


def rectify(rig, L_raw, R_raw, maps=None):
    """The raw pair as the rig believes it should be seen, 0 where a camera
    saw nothing (and nowhere else)."""
    out = []
    for im, (x, y) in zip((L_raw, R_raw), rig.maps() if maps is None else maps):
        a = np.maximum(cv2.remap(im, x, y, match.READ, borderMode=cv2.BORDER_REPLICATE), 1)
        a[(x < 0) | (x > im.shape[1] - 1) | (y < 0) | (y > im.shape[0] - 1)] = 0
        out.append(a)
    return tuple(out)


def level(rig, L_raw, R_raw, prior, d_max, knocked_px=40.0, scale=2, rounds=3):
    """Bring a rig that has been knocked back to where matching works.

    Semi-global matching searches along rows, and at half size it needs them
    to agree to about a pixel: five pixels of vertical misalignment, a third
    of a degree of pitch on these cameras, and it finds nothing at all.  ORB
    features do not care where the rows are.  They are paired across the two
    pictures, the vertical offset most of them agree on is taken, and pitch,
    roll and the rest are solved from those that keep to it.  Yaw comes back
    as uncertain as it went in.

    knocked_px: how far out of line to look.  Returns the rig moved, or
    raises if the pictures do not match at all.
    """
    for k in range(rounds):
        L, R = rectify(rig, L_raw, R_raw)
        (ka, da), (kb, db) = _orb(L, scale, 4000), _orb(R, scale, 4000)
        pairs = [] if da is None or db is None else cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
        a = np.array([ka[m.queryIdx].pt for m in pairs]).reshape(-1, 2) * scale + scale / 2
        b = np.array([kb[m.trainIdx].pt for m in pairs]).reshape(-1, 2) * scale + scale / 2
        dx, dy = a[:, 0] - b[:, 0], b[:, 1] - a[:, 1]
        ok = (dx > 0) & (dx < d_max) & (np.abs(dy) < knocked_px)
        # the offset with the most followers within a couple of ORB's own errors
        near = 3.0 * scale
        if ok.sum() < bundle.MIN_POINTS:
            raise ValueError("only %d features in both pictures" % ok.sum())
        votes = np.array([(np.abs(dy[ok] - q) < near).sum() for q in np.arange(-knocked_px, knocked_px + 1, scale)])
        at = np.arange(-knocked_px, knocked_px + 1, scale)[int(np.argmax(votes))]
        ok &= np.abs(dy - at) < 2 * near
        if votes.max() < 0.3 * len(votes) and ok.sum() < bundle.MIN_POINTS:
            raise ValueError("the two pictures do not line up at any offset")
        raw = np.stack(rig.to_raw(*rig.norm(a[ok, 0], a[ok, 1]), *rig.norm(b[ok, 0], b[ok, 1])), 1)[:, None]
        sig = np.full(raw.shape, 0.7 * scale)                    # ORB places a corner to its own pixel
        rig = bundle.solve(Tracks(raw, sig), rig, prior, np.eye(3)[None], np.zeros((1, 3)),
                           bundle.triangulate(rig, raw[:, 0], 1e-5)).rig
        if abs(at) <= scale and k:
            break
    return rig


def _apply(H, p):
    q = np.concatenate([p, np.ones((len(p), 1))], 1) @ H.T
    return q[:, :2] / q[:, 2:]


class Tracker:
    """Feed pairs in order with add(); read tracks() when done.

    rig: the StereoRig the pictures were rectified with.  d_max: px, the
    largest disparity searched (the nearest range worth having).  usable:
    boolean mask of the left picture, e.g. without the robot's own nose.
    """

    def __init__(self, rig, d_max, n_first=900, n_more=300, spacing=16, usable=None, turns=None):
        self.rig, self.d_max, self.spacing, self.usable, self.turns = rig, d_max, spacing, usable, turns
        self.n_first, self.n_more = n_first, n_more
        self.prev = None
        self.p, self.id = np.zeros((0, 2), np.float32), np.zeros(0, int)      # live points, cv2 pixels
        self.ref = np.zeros(0, int)                  # the picture each is anchored to, where in it, and at
        self.ref_p, self.ref_d = np.zeros((0, 2)), np.zeros(0)               # what disparity
        self.count = 0
        self.lefts, self.frames = [], []

    def _follow(self, L):
        lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                  minEigThreshold=1e-4, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        H = _turn_guess(self.prev, L) if self.turns is None else self.turns[len(self.frames)]
        guess = self.p if H is None else _apply(H, self.p.astype(float)).astype(np.float32)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(self.prev, L, self.p[:, None], guess[:, None].copy(), **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(L, self.prev, q, self.p[:, None].copy(), **lk)
        h, w = L.shape
        q = q[:, 0]
        i, j = np.clip(q[:, 1], 0, h - 1).astype(int), np.clip(q[:, 0], 0, w - 1).astype(int)
        keep = ((ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm(back[:, 0] - self.p, axis=1) < 0.5)
                & match.whole(L, 20)[i, j])
        if self.usable is not None:
            keep &= self.usable[i, j]
        self._keep(keep, q)

    def _keep(self, m, p=None):
        self.p = (self.p if p is None else p)[m]
        self.id, self.ref, self.ref_p, self.ref_d = self.id[m], self.ref[m], self.ref_p[m], self.ref_d[m]

    def _anchor(self, L, surface):
        """Find each followed point again in L from the picture it is
        anchored to, and move the anchor when the point has grown too much
        for the two windows to hold the same thing."""
        d, _, _ = surface.at(self.p[:, 0] + 0.5, self.p[:, 1] + 0.5)
        ratio = d / self.ref_d
        ok = np.isfinite(ratio) & (ratio > 0.5) & (ratio < 2.0)
        p = self.p.astype(float)
        for k in np.unique(self.ref):
            m = np.where(ok & (self.ref == k))[0]
            if not len(m):
                continue
            q, ncc, _, moved = match.align(self.lefts[k], L, self.ref_p[m], p[m], ratio[m, None, None] * np.eye(2))
            ok[m] = (ncc > 0.85) & (moved < 2.0)
            p[m] = q
        self._keep(ok, p)
        far = np.abs(np.log(ratio[ok])) > np.log(REGROW)
        if far.any():                                # a new anchor sits on a whole pixel: a new point, near the old
            self._new(np.round(self.p[far]).astype(np.float32), d[ok][far], len(self.lefts))
            self._keep(np.concatenate([~far, np.ones(far.sum(), bool)]))

    def _new(self, p, d, k):
        self.p = np.concatenate([self.p, p]).astype(np.float32)
        self.id = np.concatenate([self.id, np.arange(self.count, self.count + len(p))])
        self.count += len(p)
        self.ref = np.concatenate([self.ref, np.full(len(p), k)])
        self.ref_p, self.ref_d = np.concatenate([self.ref_p, p]), np.concatenate([self.ref_d, d])

    def add(self, L, R):
        """One rectified pair (uint8, single channel)."""
        surface = match.coarse(L, R, self.d_max)
        if self.prev is not None and len(self.p):
            self._follow(L)
            self._anchor(L, surface)
        mask = np.full(L.shape, 255, np.uint8) if self.usable is None else self.usable.astype(np.uint8) * 255
        for x, y in self.p:
            cv2.circle(mask, (int(x), int(y)), self.spacing - 2, 0, -1)
        new = match.corners(L, self.n_first if self.prev is None else self.n_more, self.spacing, 0.004, mask) - 0.5
        d, _, _ = surface.at(new[:, 0] + 0.5, new[:, 1] + 0.5)
        with np.errstate(invalid="ignore"):
            ok = d > 0.5                             # a point at the horizon has no scale to be followed by
        self._new(new[ok], d[ok], len(self.lefts))
        self.lefts.append(L)
        m = match.match(L, R, self.p[:, 0] + 0.5, self.p[:, 1] + 0.5, surface=surface)
        self.frames.append((self.id.copy(), m, m.good()))
        self.prev = L
        return m

    def tracks(self):
        K = len(self.frames)
        obs, sig = np.full((self.count, K, 4), np.nan), np.full((self.count, K, 4), FOLLOW_SIGMA_PX)
        for k, (i, m, g) in enumerate(self.frames):
            o = np.stack(self.rig.to_raw(*self.rig.norm(m.u, m.v), *self.rig.norm(m.u - m.d, m.v + m.e)), 1)
            o[~g] = np.nan                     # a point without a match says nothing about the calibration here
            obs[i, k] = o
            sig[i, k, 2:] = np.where(g, np.hypot(STEREO_FLOOR_PX, np.minimum(np.nan_to_num(m.sigma, nan=1.0), 1.0)), 1.0)[:, None]
        return Tracks(obs, sig)
