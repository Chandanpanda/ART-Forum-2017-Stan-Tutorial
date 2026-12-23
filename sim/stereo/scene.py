"""Rendered stereo pairs whose every pixel's range is known.

The matcher and the calibration are judged in hundredths of a pixel, so the
pictures they are judged on have to be right to better than that.  MuJoCo's
renderer (the repo's others) samples textures with a filter nobody can
check at that level, and stops at a pinhole.  This one casts each pixel's
own rays, through the real lens model (batline.rig.lens), at textured flat
boards, and does what a sensor does: averages over the pixel, blurs with
the lens, collects photons, reads out with noise, line by line in time.

    texture    dead leaves (Matheron 1968; Lee, Mumford & Huang 2001):
               opaque shapes with a power law of sizes, dropped on top of
               one another.  It has photographs' edges and photographs'
               1/f spectrum, so sub-pixel error behaves as on photographs
    pixel      ss x ss rays, each filtered by a mip level chosen from its
               own footprint; then the lens's Gaussian blur
    noise      photon shot noise and read noise in electrons, then an 8-bit
               square-root encoding, which is what a gamma curve is for
    shutter    every line at its own instant, if the rig is moving

World and camera frames are x right, y down, z forward, in metres.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from batline.rig.lens import rodrigues


@dataclass
class Sensor:
    """What the picture's quality depends on beyond the lens geometry."""
    full_well: float = 4500.0     # e- at full scale (1.12 um back-lit pixel) [VERIFY: photon transfer curve]
    read_noise: float = 2.5       # e- rms [VERIFY: same]
    blur_px: float = 0.75         # 1 sigma of lens and diffraction together [VERIFY: slanted edge]
    exposure: float = 0.6         # where a mid-grey scene's brightest leaf sits, of full scale
    line_time: float = 18.9e-6    # s per row, full-resolution mode [VERIFY: sensor mode table]
    noise: bool = True


def dead_leaves(size=1025, leaves=9000, r_min=1.5, seed=0):
    """A size x size float texture in 0..1 of overlapping opaque ellipses,
    radii with density ~ r^-3 from r_min px up to a quarter of the tile."""
    rng = np.random.default_rng(seed)
    im = np.full((size, size), 0.5, np.float32)
    r_max = size / 4.0
    q = rng.random(leaves)
    r = (r_min ** -2 - q * (r_min ** -2 - r_max ** -2)) ** -0.5
    for k in range(leaves):
        a, b = 2.0 * r[k], 2.0 * r[k] * rng.uniform(0.4, 1.0)
        cv2.ellipse(im, (tuple(rng.random(2) * size), (a, b), rng.uniform(0, 180)), float(rng.beta(1.3, 1.3)), -1)
    return im


class Texture:
    """A tile and its mip pyramid.  Level l's pixel i sits on level 0's
    2^l i (pyrDown keeps the even pixels), so levels do not shift -- as long
    as every level repeats with the same period, which wants a side of
    2^k + 1.  With 1024 the levels slid apart by two pixels a tile, a board
    seemed to creep as its range changed, and the calibration read 0.1 px
    of yaw that was the renderer's."""

    def __init__(self, im):
        n = im.shape[0] - 1
        if im.shape[0] != im.shape[1] or n & (n - 1):
            raise ValueError("a tile is square, 2^k + 1 on a side; this one is %d x %d" % im.shape)
        self.levels = [im.astype(np.float32)]
        while min(self.levels[-1].shape) > 16:
            self.levels.append(cv2.pyrDown(self.levels[-1], borderType=cv2.BORDER_REFLECT_101))

    def sample(self, x, y, footprint):
        """Value at level-0 coordinates (x, y), filtered to `footprint` of
        its pixels: trilinear.  1-D float32 arrays."""
        lv = np.clip(np.log2(np.maximum(footprint, 1e-6)), 0, len(self.levels) - 1.001)
        lo = lv.astype(int)
        out = np.zeros(len(x), np.float32)
        for l in np.unique(lo):
            m = lo == l
            a = (lv[m] - l).astype(np.float32)
            v = [self._read(l + k, x[m], y[m]) for k in (0, 1)]
            out[m] = v[0] * (1 - a) + v[1] * a
        return out

    def _read(self, l, x, y):
        im = self.levels[l]
        n = im.shape[0] - 1
        s = 2.0 ** -l
        # reflect the coordinate itself: the tile repeats as its mirror image
        fold = lambda q: np.abs((q * s + n) % (2 * n) - n)
        X, Y = fold(x).astype(np.float32), fold(y).astype(np.float32)
        # cv2.remap's destination is limited to 32767 a side: fold the list into a picture
        w = 4096
        pad = -len(X) % w
        X, Y = np.pad(X, (0, pad)).reshape(-1, w), np.pad(Y, (0, pad)).reshape(-1, w)
        return cv2.remap(im, X, Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).ravel()[:X.size - pad]


@dataclass
class Board:
    """A flat textured rectangle: its centre, two unit edges, its size."""
    p: np.ndarray
    right: np.ndarray
    down: np.ndarray
    w: float
    h: float
    texture: Texture
    per_m: float                       # texture pixels per metre
    offset: tuple = (0.0, 0.0)         # texture pixels, so boards sharing a tile differ
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))      # m/s

    @property
    def normal(self):
        return np.cross(self.right, self.down)

    def corners(self):
        a, b = self.right * self.w / 2, self.down * self.h / 2
        return np.stack([self.p - a - b, self.p + a - b, self.p + a + b, self.p - a + b])


@dataclass
class Motion:
    """The rig's pose and rates at the middle of the frame.  R, C: world to
    left camera, and the left camera's centre.  v m/s and w rad/s are in the
    world and in the camera."""
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    C: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    w: np.ndarray = field(default_factory=lambda: np.zeros(3))


class Scene:
    def __init__(self, boards, sky=0.75):
        self.boards, self.sky = boards, sky

    # ------------------------------------------------------------ geometry
    def cast(self, origin, d, when=0.0):
        """Nearest board along rays: origin (3,) or (N,3), d (N,3) world
        directions.  -> distance factor s (inf for sky), board index (-1)."""
        N = len(d)
        best, who = np.full(N, np.inf), np.full(N, -1)
        for i, b in enumerate(self.boards):
            s, a, c = self._hit(b, origin, d, when)
            m = (s > 1e-3) & (s < best) & (np.abs(a) <= b.w / 2) & (np.abs(c) <= b.h / 2)
            best[m], who[m] = s[m], i
        return best, who

    @staticmethod
    def _hit(b, origin, d, when):
        n, p = b.normal, b.p + b.velocity * when
        rel = np.asarray(origin) - p
        den = d @ n
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        s = -(rel @ n) / den
        return s, rel @ b.right + s * (d @ b.right), rel @ b.down + s * (d @ b.down)

    # ----------------------------------------------------------- the picture
    def render(self, lens, R, C, sensor=None, motion=None, when=0.0, ss=2, seed=0, roi=None):
        """One camera's 8-bit picture.  R, C: world to camera and its centre
        at mid-frame.  roi: (u0, v0, w, h) in raw pixels, the whole sensor if
        None.  `motion` gives the rolling shutter its rates."""
        sensor = Sensor() if sensor is None else sensor
        u0, v0, W, H = (0, 0, lens.W, lens.H) if roi is None else roi
        pad = int(np.ceil(3 * sensor.blur_px))       # rendered wider, so the blur has neighbours
        shape = (H + 2 * pad, W + 2 * pad)
        line = None
        if motion is not None and sensor.line_time and (np.any(motion.v) or np.any(motion.w)):
            line = (np.arange(shape[0]) + v0 - pad + 0.5 - lens.H / 2) * sensor.line_time
        acc = np.zeros(shape, np.float32)
        for d in _rays(lens, shape, u0 - pad, v0 - pad, ss):
            acc += self._shade(lens, R, C, d, (u0 - pad, v0 - pad), motion, line, when, ss)
        acc /= ss * ss
        if sensor.blur_px > 0:
            acc = cv2.GaussianBlur(acc, (0, 0), sensor.blur_px)
        e = acc[pad:pad + H, pad:pad + W] * sensor.exposure * sensor.full_well
        if sensor.noise:
            rng = np.random.default_rng(seed)
            e = e + rng.standard_normal(e.shape, np.float32) * np.sqrt(np.maximum(e, 0) + sensor.read_noise ** 2)
        x = np.clip(e / sensor.full_well, 0, 1)
        return np.round(255.0 * np.sqrt(x)).astype(np.uint8)

    def _shade(self, lens, R, C, d, corner, motion, line, when, ss):
        """The scene along one set of rays d (H, W, 3), camera frame."""
        H, W = d.shape[:2]
        val = np.full((H, W), self.sky, np.float32)
        z = np.full((H, W), np.inf, np.float32)
        C = np.asarray(C, float)
        for b in self.boards:
            box = self._box(b, lens, R, C, (H, W), corner)
            if box is None:
                continue
            i, j = box
            q = d[i, j]
            origin = C
            if line is None:
                D = q @ R.astype(np.float32)
            else:
                # each line looks from where the rig is at that line's instant.
                # Over a frame's few milliseconds first order is exact to 1e-6
                t = line[i][:, None, None]
                D = (q + np.cross(np.broadcast_to(motion.w, q.shape), q) * t) @ R
                origin = C + motion.v * t
            s, a, c = self._hit(b, origin, D, when)
            ok = (s > 1e-3) & (s < z[i, j]) & (np.abs(a) <= b.w / 2) & (np.abs(c) <= b.h / 2)
            if not ok.any():
                continue
            s, a, c, D = s[ok], a[ok], c[ok], D[ok]
            slant = np.abs(D @ b.normal) / np.linalg.norm(D, axis=1)
            # footprint of one ray on the board, in texture pixels: across the
            # slant it is stretched, and the geometric mean of the two is used
            foot = s / (lens.fx * ss) * b.per_m / np.sqrt(np.maximum(slant, 0.02))
            V, Z = val[i, j], z[i, j]                # views: boolean writes land in the picture
            V[ok] = b.texture.sample((a * b.per_m + b.offset[0]).astype(np.float32),
                                     (c * b.per_m + b.offset[1]).astype(np.float32), foot)
            Z[ok] = s
        return val

    @staticmethod
    def _box(b, lens, R, C, shape, corner, steps=6):
        """(rows, columns) slices of the rays that can hit the board: its
        outline's box, the outline walked in steps because a lens bends it.
        The whole picture if it comes near or behind the camera."""
        k = b.corners()
        w = np.linspace(0, 1, steps, endpoint=False)[:, None]
        q = (np.concatenate([k[m] * (1 - w) + k[(m + 1) % 4] * w for m in range(4)]) - C) @ R.T
        if (q[:, 2] <= 0).all():
            return None
        H, W = shape
        if (q[:, 2] < 0.2).any() or np.abs(q[:, :2] / q[:, 2:]).max() > 2:      # outside the lens model's field
            return slice(0, H), slice(0, W)
        x, y = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
        u, v = lens.pixel(x, y)
        g = 0.02 * lens.fx                            # what a line's rate or a bent edge can add
        i0, i1 = int(v.min() - corner[1] - g), int(v.max() - corner[1] + g) + 1
        j0, j1 = int(u.min() - corner[0] - g), int(u.max() - corner[0] + g) + 1
        i0, i1, j0, j1 = max(i0, 0), min(i1, H), max(j0, 0), min(j1, W)
        return (slice(i0, i1), slice(j0, j1)) if i1 > i0 and j1 > j0 else None


_RAYS = {}


def _chebyshev(lo, hi, at, n=32):
    """n nodes on [lo, hi], and the matrix that takes values there to values
    at `at` (barycentric interpolation: Berrut & Trefethen 2004)."""
    k = np.arange(n)
    node, w = np.cos(np.pi * k / (n - 1)), np.where(k % 2, -1.0, 1.0) * np.where((k == 0) | (k == n - 1), 0.5, 1.0)
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    d = (np.asarray(at, float)[:, None] - mid) / half - node
    on = np.abs(d) < 1e-13
    A = w / np.where(on, 1.0, d)
    A = np.where(on.any(1, keepdims=True), on, A / A.sum(1, keepdims=True))
    return mid + half * node, A


def _rays(lens, shape, u0, v0, ss):
    """The ss^2 ray grids of a picture, (H, W, 3) float32.  The lens is
    inverted at 32 x 32 points and interpolated from there: it is a smooth
    function, and that reproduces it to 1e-9 px (check_scene).  The last few
    grids are kept."""
    key = (tuple(lens.params()), lens.W, lens.H, shape, u0, v0, ss)
    if key not in _RAYS:
        while len(_RAYS) >= 2:
            _RAYS.pop(next(iter(_RAYS)))
        out, (H, W) = [], shape
        for sy in (np.arange(ss) + 0.5) / ss:
            for sx in (np.arange(ss) + 0.5) / ss:
                nu, A = _chebyshev(u0, u0 + W, u0 + np.arange(W) + sx)
                nv, B = _chebyshev(v0, v0 + H, v0 + np.arange(H) + sy)
                x, y = lens.ray(*np.meshgrid(nu, nv))
                out.append(np.stack([B @ x @ A.T, B @ y @ A.T, np.ones(shape)], -1).astype(np.float32))
        _RAYS[key] = out
    return _RAYS[key]


# ================================================================ THE RIG IN IT
def shoot(scene, rig, motion=None, sensor=None, when=0.0, delay=0.0, seed=0, ss=2, roi=None):
    """The raw pair a rig as it really stands takes.  delay: s, how much
    later the right camera's frame starts."""
    m = Motion() if motion is None else motion
    L = scene.render(rig.left, m.R, m.C, sensor, motion, when, ss, seed=2 * seed, roi=roi)
    # the right camera at its own instant
    Rl = rodrigues(-m.w * delay) @ m.R if delay else m.R
    Cl = m.C + m.v * delay
    arm = np.cross(m.w, rig.b) @ m.R if motion is not None else np.zeros(3)        # turning swings it round the left one
    R = scene.render(rig.right, rig.R @ Rl, Cl + Rl.T @ rig.b, sensor, None if motion is None else
                     Motion(rig.R @ Rl, Cl, m.v + arm, rig.R @ m.w), when + delay, ss, seed=2 * seed + 1, roi=roi)
    return L, R


def true_range(scene, truth, belief, u, v, motion=None, when=0.0):
    """m: the range (along the true rectified z) of what the left camera sees
    at pixels (u, v) of the pictures `belief` rectified.  inf for sky."""
    m = Motion() if motion is None else motion
    x, y = belief.norm(u, v)
    uL, vL, _, _ = belief.to_raw(x, y, x, y)
    x, y = truth.left.ray(uL, vL)
    d = np.stack([x, y, np.ones_like(x)], -1)
    s, _ = scene.cast(m.C, d @ m.R, when)
    return s * (d @ truth.rectification()[2])


# ================================================================== A PLACE
def place(seed=0, n=46, near=7.0, far=320.0, height=1.6, half_fov=0.62, tile=1025, tiles=6):
    """Ground, a skyline at 2 km and `n` boards in between, their ranges
    log-uniform, sized to a like angle each: a scene with something to look
    at in every direction and at every range."""
    rng = np.random.default_rng(seed)
    tex = [Texture(dead_leaves(tile, seed=100 * seed + k)) for k in range(tiles)]
    ex, ey, ez = np.eye(3)
    boards = [Board(np.array([0.0, height, 200.0]), ex, ez, 1600.0, 400.0, tex[0], 40.0),
              Board(np.array([0.0, -60.0, 2000.0]), ex, ey, 4000.0, 220.0, tex[1], 0.6)]
    ranges = np.exp(rng.permutation(np.linspace(np.log(near), np.log(far), n)))
    for k, Z in enumerate(ranges):
        yaw = rng.uniform(-0.6, 0.6)
        right = np.array([np.cos(yaw), 0.0, np.sin(yaw)])
        w, h = Z * rng.uniform(0.06, 0.22), Z * rng.uniform(0.08, 0.3)
        x = Z * rng.uniform(-half_fov, half_fov)
        y = height - h / 2 - Z * max(0.0, rng.uniform(-0.25, 0.25))
        # texture density set so a texel is about a third of a pixel at this range
        boards.append(Board(np.array([x, y, Z]), right, ey, w, h, tex[2 + k % (tiles - 2)], 6000.0 / Z,
                            tuple(rng.uniform(0, 4000, 2))))
    return Scene(boards)
