"""A walk with the camera that nobody took, to try everything on before there
is a camera: painted boards in a field, 7 to 320 m away, and a wall straight
ahead that is 100 m off as the walk begins.  scene.py draws them.  The checks
try everything on such walks too (scripts/stereo/common.py).

    python3 -m stereo.field example FOLDER

THE CALIBRATION PUT BESIDE IT IS THE BENCH'S, and the camera has moved since,
as drift.py has it, so there is something for the walk to put right.
"""
import os

import numpy as np

from batline.rig.lens import Lens, rodrigues

from .. import drift, rig as rigs, scene
from . import bench, pairs

# Camera Module 2 read out in twos, the size its lens is counted on to
# resolve, with a small lens's sort of barrel distortion.
W, H, F = 1640, 1232, 1357.0
DISTORTION = dict(k1=0.16, k2=-0.36, k3=0.15)
BASELINE = 0.95
WALL = 100.0, 14.0, 10.0             # m: how far off as the walk begins, how wide and how high
SEED, PAIRS = 258, 6                 # a field where nothing hides the wall, and a camera that has moved enough to see; and as many as a walk takes


def lens(rng):
    """One module as it comes: no two alike."""
    fx = F * (1 + rng.normal(0, 0.01))
    return Lens(W, H, fx, fx * (1 + rng.normal(0, bench.PIXELS)), W / 2 + rng.normal(0, 12), H / 2 + rng.normal(0, 12),
                DISTORTION["k1"] + rng.normal(0, 0.01), DISTORTION["k2"] + rng.normal(0, 0.02), DISTORTION["k3"],
                rng.normal(0, 4e-4), rng.normal(0, 4e-4))


def camera(seed, how=drift.Drift(), crooked=0.008):
    """(as it stands, as the bench left it): two modules glued on by hand,
    then one draw of every movement drift.py allows.  crooked: rad, 1 sigma of
    how one faces against the other, each way."""
    rng = np.random.default_rng(seed)
    built = rigs.StereoRig(lens(rng), lens(rng), rodrigues(rng.normal(0, crooked, 3)),
                           np.array([BASELINE, rng.normal(0, 0.002), rng.normal(0, 0.002)]))
    return drift.drifted(built, how, rng), built


def step(k, stride=0.9, sway=(0.6, 2.0, 1.0)):
    """Where a person holding the camera is after k steps: forward, a little
    across, a hand's height up and down, turned by a few degrees."""
    a = np.radians(np.array(sway) * [np.sin(1.9 * k), np.sin(1.3 * k + 0.4), np.sin(2.3 * k)]) if k else np.zeros(3)
    return scene.Motion(rodrigues(a), np.array([0.1 * k * stride, 0.03 * np.sin(2.0 * k), k * stride]))


def field():
    """scene.place, and the wall in it."""
    boards = scene.place(SEED).boards
    ground, (z, w, h) = boards[0].p[1], WALL
    return scene.Scene(boards + [scene.Board(np.array([0.0, ground - h / 2, z]), np.array([1.0, 0, 0]), np.array([0.0, 1, 0]), w, h, boards[2].texture, 6000.0 / z)])


def write(folder, say=print):
    """The pairs and rig.json; and how far the wall is from the camera in
    each, m."""
    truth, built = camera(SEED)
    there, wall = field(), []
    for k in range(PAIRS):
        pairs.save(folder, k, *scene.shoot(there, truth, step(k), seed=k))
        wall.append(float(scene.true_range(there, truth, truth, np.array([W / 2]), np.array([H / 2]), step(k))[0]))
        say("pair %d of %d" % (k + 1, PAIRS))
    rigs.write(built, os.path.join(folder, "rig.json"))
    return wall
