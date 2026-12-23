"""What one reading of the camera is worth, term by term.

Everything that can come between the scene and the number, in the units it
happens in, brought to one of two kinds:

    a match read in the wrong place       dZ = Z^2 / B * angle
    a ruler of the wrong length           dZ = Z * relative error

The first grows with the square of the range and is why the camera is a
metre long; the second does not care how long it is.

Where a term comes from is part of the term.  MEASURED ones were measured on
other people's cameras (Argoverse 2's stereo pair, scripts/stereo/
road_evidence.py) in pixels of a picture that is sharp to the pixel, which is
what carries over; nothing here has been measured on our own hardware yet.
"""
from dataclasses import dataclass

import numpy as np

from spine import metrics
from spine.duty import Duty, QUADROTOR

from . import parts
from .bundle import CALIBRATION_FLOOR_PX
from .match import MATCH_PX

# how well the ruler is known: a millimetre in a metre, off a steel rule
# between two marks on the camera collars, and a focal length from a printed
# board.  [VERIFY both when the first bar exists]
BASELINE_M = 1e-3
FOCAL_REL = 1e-3

# HOW IT IS USED.  In the hand or on a tripod: turned any way up, which
# changes the load by its own weight, with the sun on one side of it.
HAND = Duty(name="hand or tripod", manoeuvre_g=1.0, soak_K=20.0, gradient_K=10.0, ang_accel=1.0)
# how fast it turns while a pair is being taken, rad/s: what a late right
# picture is multiplied by.  A tripod does not turn; a hand held still turns
# a few degrees a second, a drone holding its place about as much
TURN_RAD_S = np.radians(5.0)
DUTIES = (HAND, QUADROTOR)


def bar_yaw(model, duty):
    """{cause: rad} by which the bar turns the two cameras against each other
    between one calibration and the next: load, sun and warmth.  spine's
    model, statics only, which is a tenth of a second where its full sweep
    with the vibration modes is many."""
    yaw = lambda f: abs(metrics.relative_pose(model, model.solve(f)).yaw)
    warm = metrics.thermal_cases(model, duty)
    return {"its own weight": max(yaw(f) for f in metrics.accel_cases(model, duty).values()),
            "sun on one side": max(yaw(f) for k, (f, _) in warm.items() if "gradient" in k),
            "a warmer day": max(yaw(f) for k, (f, _) in warm.items() if "soak" in k)}


@dataclass(frozen=True)
class Budget:
    """1 sigma of each term; `angles` in rad, `ruler` relative."""
    baseline: float                 # m
    angles:   dict
    ruler:    dict

    def terms(self, Z):
        """{term: m} at range Z."""
        Z = np.asarray(Z, float)
        out = {k: Z ** 2 / self.baseline * v for k, v in self.angles.items()}
        out.update({k: Z * v for k, v in self.ruler.items()})
        return out

    def error(self, Z):
        """m, 1 sigma of one reading at range Z, all terms independent."""
        return np.sqrt(sum(v ** 2 for v in self.terms(Z).values()))

    def reach(self, relative):
        """m: the range at which one reading is off by this fraction of it."""
        a = sum(v ** 2 for v in self.angles.values()) / self.baseline ** 2
        r = sum(v ** 2 for v in self.ruler.values())
        return float(np.sqrt(max(relative ** 2 - r, 0.0) / a))


def budget(camera, baseline, yaw, turn=TURN_RAD_S, sharp=False):
    """The Budget of `camera` on a bar of `baseline` m that moves by `yaw`
    (bar_yaw).  `sharp`: take the lens to resolve every pixel of the full
    picture instead of only camera.sharp_W."""
    W = camera.W if sharp else camera.sharp_W
    px = camera.W / W / camera.f_px                 # rad a pixel of the picture that is sharp to the pixel
    angles = {"matching": MATCH_PX * px, "calibration": CALIBRATION_FLOOR_PX * px, "the right picture late": parts.SYNC_S * turn}
    angles.update(yaw)
    return Budget(baseline, angles, {"baseline's length": BASELINE_M / baseline, "focal length": FOCAL_REL})
