"""The stereo camera as believed: two lenses, where the right one sits, and
what has moved since that was measured.

TWO LAYERS, because two different things happen at two different times.

The BENCH calibration is done once, with a target: each lens's focal
length, centre and Brown-Conrady distortion (batline.rig.lens, the repo's
one lens model), and the right camera's pose from the left's.

The MOVEMENT `c` is everything that has happened since, and whatever the
bench left behind: 21 small numbers, in the physical parameters themselves,
estimated from pictures by bundle.calibrate and carried with their
covariance.  It is one vector, always from the bench values, never a chain
of corrections on corrections.

    wx wy wz                 rad   the right camera's rotation against the
                                   left.  wy is the yaw: the one that is a
                                   range error and nothing else
    by bz                    m     the right camera across the baseline.
                                   Its LENGTH is not here: it is the ruler,
                                   known from building the bar, and no
                                   picture can see it
    cx cy s k1 k2 k3 p1 p2   x 2   each lens: the centre (px), the focal
                                   length (relative), distortion

WHY k2 AND k3 ARE THERE, when no lens moves by them.  A bench calibration
leaves a tenth of a pixel of high-order distortion behind.  Standing still
nothing shows; in a turn every point crosses the picture, reads it as its own
motion, and the nearest free parameters (centre, focal length, p1) bend to
suit it and take the yaw with them.  One of 42 road drives came out worse than
it went in for exactly that, with a sigma that said all was well.

`left`, `right`, `R` and `b` read with the movement applied, so nothing
that uses a rig has to know there are two layers.

Frames are computer vision's (x right, y down, z forward).  Lengths here are
METRES, because ranges are; the spine and the truss are in mm.  Pixels are
the repo's: pixel (i, j) covers [j, j+1) x [i, i+1), its centre is at
(j + 0.5, i + 0.5).  OpenCV puts it at (j, i), so every call into cv2 from
this package shifts by half a pixel.
"""
import json
from dataclasses import dataclass, field, replace

import numpy as np

from batline.rig.lens import Lens, rodrigues

LENS_NAMES = ("cx", "cy", "s", "k1", "k2", "k3", "p1", "p2")
NAMES = ("wx", "wy", "wz", "by", "bz") + tuple(k + "L" for k in LENS_NAMES) + tuple(k + "R" for k in LENS_NAMES)
NC = len(NAMES)
I_W, I_B, I_L, I_R = slice(0, 3), slice(3, 5), slice(5, 13), slice(13, 21)


def moved_lens(l, c):
    """A lens with LENS_NAMES added; s is a relative focal length."""
    return replace(l, cx=l.cx + c[0], cy=l.cy + c[1], fx=l.fx * (1 + c[2]), fy=l.fy * (1 + c[2]),
                   k1=l.k1 + c[3], k2=l.k2 + c[4], k3=l.k3 + c[5], p1=l.p1 + c[6], p2=l.p2 + c[7])


def across(b):
    """The two unit directions across a baseline: down-ish and forward-ish."""
    x = b / np.linalg.norm(b)
    z = np.array([0.0, 0.0, 1.0])
    z = z - x * (z @ x)
    z /= np.linalg.norm(z)
    return np.cross(z, x), z


@dataclass(frozen=True)
class StereoRig:
    bench_left: Lens
    bench_right: Lens
    bench_R: np.ndarray                # X_right = R (X_left - b)
    bench_b: np.ndarray                # the right camera's centre in the left's frame, m
    c: np.ndarray = field(default_factory=lambda: np.zeros(NC))
    cov: np.ndarray = field(default_factory=lambda: np.zeros((NC, NC)))
    name: str = "stereo"
    # 1 sigma of what the bench calibration itself got wrong of each, which is
    # there to be found as much as what has moved since (bench.py fills it in)
    bench_sigma: np.ndarray = field(default_factory=lambda: np.zeros(NC))
    rolling: bool = False              # the sensors read out line by line, top to bottom, together
    cameras: tuple = (0, 1)            # the numbers the computer they are plugged into has for the left and the right one

    # ------------------------------------------- the bench values, moved by c
    @property
    def left(self):
        return moved_lens(self.bench_left, self.c[I_L])

    @property
    def right(self):
        return moved_lens(self.bench_right, self.c[I_R])

    @property
    def R(self):
        return rodrigues(self.c[I_W]) @ self.bench_R

    @property
    def b(self):
        """The baseline, turned by the movement across it and kept to length."""
        y, z = across(self.bench_b)
        v = self.bench_b + self.c[3] * y + self.c[4] * z
        return v * np.linalg.norm(self.bench_b) / np.linalg.norm(v)

    @property
    def B(self):
        return float(np.linalg.norm(self.bench_b))

    def moved(self, c, cov=None):
        """The same bench calibration with this movement instead."""
        return replace(self, c=np.array(c, float), cov=np.zeros((NC, NC)) if cov is None else np.array(cov, float))

    def scaled(self, k):
        """The same camera seen through pictures k times the size: a sensor
        read out in twos (k = 1/2), or a picture shrunk after."""
        lens = lambda l: replace(l, W=int(round(l.W * k)), H=int(round(l.H * k)), fx=l.fx * k, fy=l.fy * k, cx=l.cx * k, cy=l.cy * k)
        u = np.ones(NC)
        for q in (I_L, I_R):
            u[q.start:q.start + 2] = k               # cx, cy are in pixels; the rest have no size
        return replace(self, bench_left=lens(self.bench_left), bench_right=lens(self.bench_right),
                       c=self.c * u, cov=self.cov * np.outer(u, u), bench_sigma=self.bench_sigma * u)

    # ------------------------------------------------ the rectified pictures
    @property
    def f(self):
        """px: the rectified pictures' focal length.  The bench's, so it does
        not change under a caller's feet when the calibration does."""
        l, r = self.bench_left, self.bench_right
        return float(np.mean([l.fx, l.fy, r.fx, r.fy]))

    @property
    def size(self):
        return self.bench_left.W, self.bench_left.H

    def norm(self, u, v):
        """Rectified pixel -> normalised."""
        W, H = self.size
        return (np.asarray(u, float) - W / 2.0) / self.f, (np.asarray(v, float) - H / 2.0) / self.f

    def pix(self, x, y):
        W, H = self.size
        return self.f * np.asarray(x) + W / 2.0, self.f * np.asarray(y) + H / 2.0

    def rectification(self):
        """R_rect: X_rect = R_rect X_left.  x along the baseline, z as near
        both optical axes as that allows."""
        x = self.b / np.linalg.norm(self.b)
        z = np.array([0.0, 0.0, 1.0]) + self.R[2]
        z -= x * (z @ x)
        z /= np.linalg.norm(z)
        return np.stack([x, np.cross(z, x), z])

    def to_raw(self, xl, yl, xr, yr):
        """Rectified normalised points of the two pictures -> raw pixels
        (uL, vL, uR, vR)."""
        A = self.rectification()
        out = []
        for x, y, M, lens in ((xl, yl, A, self.left), (xr, yr, A @ self.R.T, self.right)):
            r = np.stack(np.broadcast_arrays(x, y, 1.0), -1) @ M             # rows: rectified -> this camera
            out += lens.pixel(r[..., 0] / r[..., 2], r[..., 1] / r[..., 2])
        return tuple(out)

    def from_raw(self, uL, vL, uR, vR):
        """Raw pixels -> rectified normalised (xl, yl, xr, yr)."""
        A = self.rectification()
        out = []
        for u, v, M, lens in ((uL, vL, A.T, self.left), (uR, vR, self.R @ A.T, self.right)):
            x, y = lens.ray(u, v)
            r = np.stack(np.broadcast_arrays(x, y, 1.0), -1) @ M             # rows: this camera -> rectified
            out += [r[..., 0] / r[..., 2], r[..., 1] / r[..., 2]]
        return tuple(out)

    def maps(self):
        """((mapx, mapy) left, (mapx, mapy) right) for cv2.remap: raw pictures
        to rectified ones, in cv2's pixel convention."""
        W, H = self.size
        x, y = self.norm(*np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5))
        uL, vL, uR, vR = ((q - 0.5).astype(np.float32) for q in self.to_raw(x, y, x, y))
        return (uL, vL), (uR, vR)

    # --------------------------------------------------- what range it reads
    def range(self, d):
        """m, from a rectified disparity in px."""
        return self.f * self.B / np.asarray(d, float)

    def disparity(self, Z):
        return self.f * self.B / np.asarray(Z, float)

    def disparity_gradient(self, u, v, d):
        """d (disparity read) / d c, px per unit, (..., 21), at rectified
        pixels: the raw pixels stay where they are and the reading moves."""
        u, v, d = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float), np.asarray(d, float))
        x, y = self.norm(u, v)
        raw = self.to_raw(x, y, x - d / self.f, y)
        out = np.empty(u.shape + (NC,))
        step = np.array([1e-5] * 3 + [1e-5] * 2 + [1e-2, 1e-2, 1e-5, 1e-4, 1e-4, 1e-4, 1e-5, 1e-5] * 2)
        for j in range(NC):
            e = np.zeros(NC)
            e[j] = step[j]
            hi, lo = (self.moved(self.c + s * e).from_raw(*raw) for s in (1, -1))
            out[..., j] = ((hi[0] - hi[2]) - (lo[0] - lo[2])) * self.f / (2 * step[j])
        return out

    def calibration_sigma_px(self, u, v, d):
        """px, 1 sigma: what not knowing the movement better leaves on the
        disparity at each pixel."""
        G = self.disparity_gradient(u, v, d)
        return np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", G, self.cov, G), 0.0))

    # --------------------------------------------------------------- on disk
    def to_dict(self):
        lens = lambda l: {k: float(getattr(l, k)) for k in ("W", "H", "fx", "fy", "cx", "cy", "k1", "k2", "k3", "p1", "p2")}
        return dict(name=self.name, left=lens(self.bench_left), right=lens(self.bench_right),
                    R=np.asarray(self.bench_R).tolist(), b=np.asarray(self.bench_b).tolist(),
                    moved=np.asarray(self.c).tolist(), moved_cov=np.asarray(self.cov).tolist(),
                    bench_sigma=np.asarray(self.bench_sigma).tolist(), rolling=bool(self.rolling), cameras=[int(k) for k in self.cameras])

    @classmethod
    def from_dict(cls, d):
        lens = lambda q: Lens(int(q["W"]), int(q["H"]), *[q[k] for k in ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "p1", "p2")])
        return cls(lens(d["left"]), lens(d["right"]), np.array(d["R"]), np.array(d["b"]),
                   np.array(d.get("moved", np.zeros(NC))), np.array(d.get("moved_cov", np.zeros((NC, NC)))),
                   d.get("name", "stereo"), np.array(d.get("bench_sigma", np.zeros(NC))),
                   bool(d.get("rolling", False)), tuple(d.get("cameras", (0, 1))))


def read(path):
    with open(path) as f:
        return StereoRig.from_dict(json.load(f))


def write(rig, path):
    with open(path, "w") as f:
        json.dump(rig.to_dict(), f, indent=1)


def ideal(lens, B, name="stereo"):
    """A perfectly built pair: the same lens twice, B metres apart."""
    return StereoRig(lens, lens, np.eye(3), np.array([float(B), 0.0, 0.0]), name=name)


def misread(truth, belief, P):
    """What `belief` gets wrong about points that `truth` pictured.

    P: (N, 3), points in the true left camera's frame, m.  Returns
    (disparity error, vertical offset), px: read minus the disparity that
    would have given the right range."""
    P = np.asarray(P, float)
    Rt = (P - truth.b) @ truth.R.T
    raw = truth.left.pixel(P[:, 0] / P[:, 2], P[:, 1] / P[:, 2]) + truth.right.pixel(Rt[:, 0] / Rt[:, 2], Rt[:, 1] / Rt[:, 2])
    xl, yl, xr, yr = belief.from_raw(*raw)
    Z = P @ truth.rectification()[2]
    return (xl - xr) * belief.f - belief.disparity(Z), (yr - yl) * belief.f
