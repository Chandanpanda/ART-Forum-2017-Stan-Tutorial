"""Finding the same point in both pictures, to a tenth of a pixel or so.

At long range everything is in the last tenth of a pixel: a 1 m bar with
the Camera Module 2 reads 27 px at 100 m, so one tenth is a third of a per
cent.  Two stages, both standard:

    coarse   semi-global matching (Hirschmuller 2008, OpenCV's) at half
             size.  Robust, dense, good to about half a pixel
    refine   Gauss-Newton alignment of a window at full size (Lucas &
             Kanade 1981), on patches with their mean and contrast removed,
             for the disparity AND the vertical offset

Two details carry the accuracy, and check_match measures what each is worth.

THE WINDOW LEANS WITH THE SURFACE.  A wall seen at an angle, or the ground,
changes disparity across the window; a window that assumes one disparity
reads a biased one.  The coarse map is differentiated by a least-squares
plane over its own neighbourhood and the refinement window is sheared to
match.

THE VERTICAL OFFSET IS SOLVED, NOT ASSUMED ZERO.  An edge that is not
vertical turns a vertical misalignment into a disparity error.  Solving it
removes that, and what comes out is the measurement the calibration's pitch
and roll are watched with.

Every match reports its own sigma: the residual left after alignment, through
the window's own gradient energy (the Cramer-Rao bound with the measured
noise), so a blank wall says it is a blank wall.

WHERE A CAMERA SAW NOTHING IS MARKED.  Straightening a picture leaves black
wedges along its edges.  A wedge's border is a crisp edge, it is in both
pictures, and it matches itself beautifully, at a range that means nothing.
So 0 is kept for "no picture here" (tracks.rectify) and no window may hold one.

Rectified images in, rows aligned to a pixel or so.  Pixel coordinates are
the repo's (centres at +0.5).
"""
from dataclasses import dataclass

import cv2
import numpy as np

WINDOW = 15               # px, full size.  Wider averages more noise and more
                          # surface that is not the point; check_match sweeps it
SIGMA_IN_WINDOW = 0.42    # the Gaussian taper's sigma as a fraction of it
READ = cv2.INTER_LANCZOS4 # how a picture is read between its pixels.  OpenCV's
                          # bicubic (a = -0.75) MOVES it, by up to 0.04 px
                          # depending on the fraction read at, the same for every
                          # pixel of a window and of a wall; this one moves it by
                          # a hundredth or less.  check_match measures both
MATCH_PX = 0.19           # 1 sigma of one match against its neighbours on a
                          # smooth surface beyond 70 m: the median of 35 road
                          # drives (0.18 or 0.19 from one version of the solver to
                          # the next; scripts/stereo/road_evidence.py), in a
                          # picture that is sharp to the pixel.  Differs from
                          # point to point, so it averages out over a surface.
                          # The sigma a match reports of itself is the noise's
                          # alone and is smaller


@dataclass
class Surface:
    """The coarse disparity at 1/scale size: value (full-size px, NaN where
    none), and its slope in px per px along the row and the column."""
    d: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    scale: int

    def at(self, u, v):
        j = np.clip((np.asarray(u) / self.scale).astype(int), 0, self.d.shape[1] - 1)
        i = np.clip((np.asarray(v) / self.scale).astype(int), 0, self.d.shape[0] - 1)
        return self.d[i, j], self.dx[i, j], self.dy[i, j]


@dataclass
class Matches:
    u: np.ndarray             # left pixel
    v: np.ndarray
    d: np.ndarray             # disparity, px: the right pixel is (u - d, v + e)
    e: np.ndarray             # vertical offset, px
    ncc: np.ndarray           # normalised correlation of the aligned windows
    sigma: np.ndarray         # px, 1 sigma of d, from the window's own residual
    moved: np.ndarray         # px, how far refinement went from the coarse value

    def good(self, ncc=0.9, moved=2.0, offset=3.0):
        with np.errstate(invalid="ignore"):
            return (self.ncc > ncc) & (self.moved < moved) & (np.abs(self.e) < offset) & np.isfinite(self.sigma)

    def take(self, m):
        return Matches(*[getattr(self, k)[m] for k in ("u", "v", "d", "e", "ncc", "sigma", "moved")])


def whole(im, half):
    """Where a window reaching half pixels each way has picture under all of
    it: (H, W) boolean."""
    return cv2.erode((im > 0).astype(np.uint8), np.ones((2 * half + 1,) * 2, np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


def shrink(im, s):
    return im if s == 1 else cv2.resize(im, (im.shape[1] // s, im.shape[0] // s), interpolation=cv2.INTER_AREA)


def coarse(L, R, d_max, scale=2, block=5, plane=9):
    """Semi-global matching at 1/scale size, 0 .. d_max px (full size)."""
    l, r = shrink(L, scale), shrink(R, scale)
    nd = int(np.ceil(d_max / scale / 16)) * 16
    # pad on the left so points whose match would fall off the picture keep a row to search
    l, r = (cv2.copyMakeBorder(a, 0, 0, nd, 0, cv2.BORDER_REPLICATE) for a in (l, r))
    sg = cv2.StereoSGBM_create(0, nd, block, P1=8 * block * block, P2=32 * block * block, disp12MaxDiff=1,
                               preFilterCap=31, uniquenessRatio=5, speckleWindowSize=60, speckleRange=1,
                               mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    D = sg.compute(l, r)[:, nd:].astype(np.float32) / 16.0
    D[D < 0] = np.nan
    dx, dy = slopes(D, plane)
    return Surface(D * scale, dx, dy, scale)


def slopes(D, win):
    """Least-squares plane over a win x win neighbourhood of every pixel, from
    the pixels that have a value: its two slopes, 0 where under half do."""
    ok = np.isfinite(D)
    Z, m = np.where(ok, D, 0).astype(np.float64), ok.astype(np.float64)
    h, w = D.shape
    X = np.broadcast_to(np.arange(w, dtype=np.float64)[None] - w / 2, D.shape)
    Y = np.broadcast_to(np.arange(h, dtype=np.float64)[:, None] - h / 2, D.shape)
    box = lambda a: cv2.boxFilter(a, -1, (win, win), normalize=False, borderType=cv2.BORDER_CONSTANT)
    n, sx, sy, sz = box(m), box(m * X), box(m * Y), box(Z)
    n1 = np.maximum(n, 1.0)
    cxx, cyy = box(m * X * X) - sx * sx / n1, box(m * Y * Y) - sy * sy / n1
    cxy = box(m * X * Y) - sx * sy / n1
    cxz, cyz = box(X * Z) - sx * sz / n1, box(Y * Z) - sy * sz / n1
    det = cxx * cyy - cxy ** 2
    good = (n > 0.5 * win * win) & (det > 1e-3)
    det = np.where(good, det, 1.0)
    return (np.where(good, (cyy * cxz - cxy * cyz) / det, 0.0).astype(np.float32),
            np.where(good, (cxx * cyz - cxy * cxz) / det, 0.0).astype(np.float32))


def align(A, B, pa, pb, warp=None, window=WINDOW, iters=10, reach=4.0, vertical=True):
    """Move each point of picture B until the window round it looks like the
    window round its partner in A.

    pa: (N, 2) whole pixels of A (cv2's convention, x then y), so A is read
    and not interpolated.  pb: (N, 2) where to start in B.  warp: (N, 2, 2),
    how a step in A's window goes in B's: the surface's lean between the two
    eyes, the scale between two moments.  Windows are compared with their
    mean and contrast removed.  vertical: True, the row is unknown and solved;
    False, it is where it starts; or 1 sigma, px, of how well it is known.
    Then an edge that is nearly level says so in its sigma: along such an edge
    a little up or down is a long way sideways.
    Returns pb, the correlation reached, the 1 sigma of each coordinate, and
    how far each moved.
    """
    n, h = len(pa), window // 2
    gy, gx = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32)
    gx, gy = gx.ravel(), gy.ravel()
    w = np.exp(-(gx ** 2 + gy ** 2) / (2 * (SIGMA_IN_WINDOW * window) ** 2))
    w = (w / w.sum()).astype(np.float32)
    n_eff = 1.0 / float(np.sum(w * w))
    pa, p0 = np.asarray(pa, np.float32), np.asarray(pb, np.float32)
    M = np.broadcast_to(np.eye(2, dtype=np.float32) if warp is None else np.asarray(warp, np.float32), (n, 2, 2))
    GX = M[:, 0, 0, None] * gx + M[:, 0, 1, None] * gy
    GY = M[:, 1, 0, None] * gx + M[:, 1, 1, None] * gy
    sample = lambda im, x, y, how: cv2.remap(im, x, y, how, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    a = sample(A, pa[:, :1] + gx, pa[:, 1:] + gy, cv2.INTER_NEAREST)
    a = a - (a @ w)[:, None]
    a /= np.sqrt((a * a) @ w)[:, None] + 1e-6
    p, ncc, sig = p0.copy(), np.zeros(n, np.float32), np.full((n, 2), np.nan, np.float32)
    live = np.where(np.isfinite(p).all(1))[0]
    for _ in range(iters):
        if not len(live):
            break
        X, Y = p[live, :1] + GX[live], p[live, 1:] + GY[live]
        q = sample(B, X, Y, READ)
        # the slopes only steer; what the answer rests on is the values
        qx = sample(B, X + 0.5, Y, cv2.INTER_CUBIC) - sample(B, X - 0.5, Y, cv2.INTER_CUBIC)
        qy = sample(B, X, Y + 0.5, cv2.INTER_CUBIC) - sample(B, X, Y - 0.5, cv2.INTER_CUBIC)
        q = q - (q @ w)[:, None]
        nq = np.sqrt((q * q) @ w)[:, None] + 1e-6
        b = q / nq
        res = a[live] - b
        # derivatives of the normalised window in x and in y
        jx, jy = (qx - (qx @ w)[:, None]) / nq, (qy - (qy @ w)[:, None]) / nq
        jx, jy = jx - b * ((b * jx) @ w)[:, None], jy - b * ((b * jy) @ w)[:, None]
        a11, a12, a22 = (jx * jx) @ w, (jx * jy) @ w, (jy * jy) @ w
        g1, g2 = (jx * res) @ w, (jy * res) @ w
        noise = (res * res) @ w / n_eff
        if vertical is False:
            a12, a22, g2 = 0 * a12, 0 * a22 + 1, 0 * g2
        elif vertical is not True:                         # what is known of the row, weighed as one more measurement
            known = noise / vertical ** 2
            a22, g2 = a22 + known, g2 + known * (p0[live, 1] - p[live, 1])
        det = np.maximum(a11 * a22 - a12 ** 2, 1e-9 * (a11 + a22) ** 2 + 1e-12)
        ncc[live] = (a[live] * b) @ w
        sig[live, 0], sig[live, 1] = np.sqrt(noise * a22 / det), np.sqrt(noise * a11 / det)
        step = np.stack([(a22 * g1 - a12 * g2) / det, (a11 * g2 - a12 * g1) / det], 1).clip(-1, 1)
        p[live] += step
        live = live[(np.hypot(*step.T) > 2e-3) & (np.abs(p[live] - p0[live]).max(1) < reach)]
    return p.astype(float), ncc, sig.astype(float), np.linalg.norm(p - p0, axis=1)


def refine(L, R, u, v, d0, dx=0.0, dy=0.0, window=WINDOW, iters=10, vertical=True):
    """The match of left pixels (u, v), any fraction, from disparity d0 and
    the surface's slope (dx, dy) there.  Returns Matches."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    d0, dx, dy = (np.broadcast_to(np.asarray(a, float), u.shape) for a in (d0, dx, dy))
    i, j = np.floor(v), np.floor(u)                  # the whole pixel each point is in
    warp = np.zeros((len(u), 2, 2))
    warp[:, 0, 0], warp[:, 0, 1], warp[:, 1, 1] = 1.0 - dx, -dy, 1.0
    p, ncc, sig, moved = align(L, R, np.stack([j, i], 1), np.stack([j - d0, i], 1), warp, window, iters, vertical=vertical)
    # both windows have to be picture all over, and the right one's reading
    # kernel reaches four pixels past it
    at = lambda im, x, y: im[np.clip(np.nan_to_num(y), 0, im.shape[0] - 1).astype(int), np.clip(np.nan_to_num(x), 0, im.shape[1] - 1).astype(int)]
    h = window // 2
    sig[~(at(whole(L, h), j, i) & at(whole(R, h + 4), np.round(p[:, 0]), np.round(p[:, 1])))] = np.nan
    # the window was centred on the pixel; the slope carries it to the point
    d = j - p[:, 0] + dx * (u - 0.5 - j) + dy * (v - 0.5 - i)
    return Matches(u, v, d, p[:, 1] - i, ncc, sig[:, 0], np.abs(j - p[:, 0] - d0))


def match(L, R, u, v, d_max=None, surface=None, **kw):
    """Coarse then fine at the given left pixels."""
    s = coarse(L, R, d_max) if surface is None else surface
    return refine(L, R, u, v, *s.at(u, v), **kw)


def corners(L, n, spacing=8, quality=0.002, mask=None, margin=20):
    """Left pixels worth matching (Shi & Tomasi 1994), at least margin pixels
    inside what the camera saw."""
    seen = whole(L, margin).astype(np.uint8) * 255
    c = cv2.goodFeaturesToTrack(L, n, quality, spacing, mask=seen if mask is None else cv2.bitwise_and(seen, mask), blockSize=5)
    return np.zeros((0, 2)) if c is None else c[:, 0].astype(float) + 0.5
