"""The bench calibration: two lenses and how one sits against the other, from
a printed chessboard (Zhang 2000, OpenCV's).

Each lens is calibrated from every picture ITS camera sees the board in; the
pair's pose then comes from the pictures where both do.  A metre of baseline
means the board has to be a couple of metres off for that, which is far for a
sheet of paper, so the pose is only a start.  `walk` finishes it, and only
needs it good to a few milliradians.

Hold the board so that it fills the picture, leans every way and reaches into
the corners; fifteen or twenty pairs, five of them from 2 m with the board in
both pictures.
"""
import numpy as np
import cv2

from batline.rig.lens import Lens

from ..rig import I_B, I_L, I_R, I_W, NC, StereoRig

GLOBAL_SHUTTER = ("imx296", "ov9281", "ov7251")      # the ones sold for the Pi; every other camera for it rolls
MIN_VIEWS = 6             # Zhang's method needs 3; the rest pay for the distortion
TRUST = 3.0               # times OpenCV's own standard deviations, which are the corners'
                          # noise and nothing else: on eight rendered lenses the truth lay
                          # 1 to 2.2 of them off, rms, and a real sheet of paper is not flat
POSE_RAD, POSE_M = 5e-3, 5e-3     # 1 sigma allowed the pair's pose from a sheet two metres away:
                          # far more than it takes (check_field), and all that `walk` needs


def find_board(im, board):
    """(N, 2) corner positions in cv2's pixels, or None."""
    ok, c = cv2.findChessboardCornersSB(im, board, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    return c.reshape(-1, 2).astype(np.float32) if ok else None


def flat(board, square):
    """The board's corners on the board, m."""
    g = np.zeros((board[0] * board[1], 3), np.float32)
    g[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2) * square
    return g


def one_lens(views, obj, size):
    """(K, distortion, rms px, 1 sigma of (fx, fy, cx, cy, k1, k2, p1, p2, k3))."""
    if len(views) < MIN_VIEWS:
        raise ValueError("the board was found in only %d pictures of one camera; %d are needed" % (len(views), MIN_VIEWS))
    rms, K, d, _, _, sd, _, _ = cv2.calibrateCameraExtended([obj] * len(views), views, size, None, None)
    return K, d, float(rms), sd.ravel()[:9]


def as_sigma(K, sd):
    """OpenCV's standard deviations in the order of rig.LENS_NAMES."""
    fx, _, cx, cy, k1, k2, p1, p2, k3 = TRUST * sd
    return np.array([cx, cy, fx / K[0, 0], k1, k2, k3, p1, p2])


def as_lens(K, d, size):
    """OpenCV's numbers as the repo's Lens: it counts pixels from their
    corners and OpenCV from their centres."""
    k1, k2, p1, p2, k3 = d.ravel()[:5]
    return Lens(size[0], size[1], K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5, k1, k2, k3, p1, p2)


def calibrate(pairs, board, square, baseline=None, name="stereo", say=lambda s: None):
    """pairs: [Pair]; board: inner corners (across, down); square: m.
    baseline: m between the lenses, off a steel rule, if it was measured --
    over a metre a rule beats a sheet of paper.  Returns a StereoRig, with a
    rolling shutter unless the pictures say they are from a sensor without."""
    seen, size = {"L": [], "R": []}, None
    for p in pairs:
        found = []
        for side, im in zip("LR", p.read()):
            size = im.shape[::-1]
            c = find_board(im, board)
            seen[side].append(c)
            found.append(side if c is not None else "-")
        say("%s  board in %s" % (p.name, " ".join(found)))
    return from_corners(seen, size, board, square, baseline, name, pairs[0].meta.get("sensor") not in GLOBAL_SHUTTER, say)


def from_corners(seen, size, board, square, baseline=None, name="stereo", rolling=True, say=lambda s: None):
    """seen: {"L": [corners, or None where the board was not found], "R":
    the same}, one entry a pair; size: (W, H)."""
    obj, lens, sigma = flat(board, square), {}, np.zeros(NC)
    sigma[I_W], sigma[I_B] = POSE_RAD, POSE_M
    for side in "LR":
        K, d, rms, sd = one_lens([c for c in seen[side] if c is not None], obj, size)
        lens[side] = (K, d)
        sigma[I_L if side == "L" else I_R] = as_sigma(K, sd)
        say("%s: focal length %.1f px (1 sigma %.1f), corners fit to %.2f px" % (side, K[0, 0], sd[0], rms))
    both = [k for k in range(len(seen["L"])) if seen["L"][k] is not None and seen["R"][k] is not None]
    if not both:
        raise ValueError("no pair shows the board to both cameras: stand further back with it for a few")
    # a board turned half round reads from the other end in one picture; a
    # view whose two poses put the right camera on the wrong side says so
    a, b = [seen["L"][k] for k in both], [seen["R"][k] for k in both]
    rms, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate([obj] * len(both), a, b, *lens["L"], *lens["R"], size,
                                                      flags=cv2.CALIB_FIX_INTRINSIC)
    where = (-R.T @ T).ravel()                                # X_right = R X_left + T = R (X_left - b)
    if rms > 5.0 or where[0] <= 0:
        raise ValueError("the pairs do not agree on where the right camera is (%.1f px): are the pictures swapped, or "
                         "is the board square, so that it reads the same upside down?" % rms)
    if baseline:
        where = where * baseline / np.linalg.norm(where)
    say("right camera %.4f m from the left, %d pairs agree to %.2f px" % (np.linalg.norm(where), len(both), rms))
    return StereoRig(as_lens(*lens["L"], size), as_lens(*lens["R"], size), R, where, name=name, bench_sigma=sigma, rolling=rolling)
