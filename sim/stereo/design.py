"""The camera as a whole: what a choice of eyes and bar costs, weighs and sees.

A Design is three choices: which camera, how long a bar, and which truss.
Everything else here is worked out from them -- the camera mounts from the
truss's own section (truss.mount), the bend from the frame model (spine), the
rods from their cut lengths, the error from budget.py -- so changing a choice
changes every number that follows from it.

HOW ONE IS CHOSEN.  Two things are wanted, a small error at long range and a
small weight, and neither has a value at which it is enough.  So the design
picked is the one with the smallest PRODUCT of the two: the point where one
per cent more weight buys exactly one per cent less error.  It needs no
target and no exchange rate.  What it does need is a floor under strength:
the error is mostly the matching's, a truss of hair would do for that, and
the choice would drift to one that breaks when it is picked up (PUSH_KG).

WHAT LIMITS THE LENGTH is not the carbon.  It is the 500 mm camera cable, the
longest Raspberry Pi's own kind comes in, with the computer in the middle.
"""
from dataclasses import dataclass, replace
from functools import cached_property
from math import ceil, pi, sqrt

import numpy as np

from spine import build, metrics
from truss import geometry, mount, structure
from truss.spec import Payload, Truss

from . import parts
from .budget import HAND, bar_yaw, budget

# kg, pressed on one camera from any side with the bar held at its middle: a
# requirement, not a result.  A firm thumb, or a cable plugged in without care
PUSH_KG = 2.0


@dataclass(frozen=True)
class Design:
    camera:  parts.Camera
    length:  float                 # mm, the truss; the cameras stand off its ends
    side:    float
    alpha:   float
    d_chord: float
    d_diag:  float

    # ------------------------------------------------------------ the bar
    @cached_property
    def truss(self):
        return Truss(length=self.length, side=self.side, alpha=build.effective_alpha(self.length, self.side, self.alpha),
                     d_chord=self.d_chord, d_diag=self.d_diag)

    @cached_property
    def nose(self):
        """The mount at each end, solved for this truss.  It is drawn for the
        Module 2 and used for every camera: a bigger one needs its own
        [VERIFY before building one]."""
        return build.Nose.around(**mount.nose_spec(geometry.TrussGeometry(self.truss), d_strut=self.d_diag))

    @cached_property
    def head_g(self):
        return self.camera.mass_g + Payload.HEAD_EXTRA

    @cached_property
    def model(self):
        return build.warren_truss(self.length, self.side, self.alpha, self.d_chord, self.d_diag,
                                  tip_mass=self.head_g, nose=self.nose)

    @cached_property
    def baseline(self):
        """m, between the two cameras."""
        m = self.model
        return float(np.linalg.norm(m.face_centre("right") - m.face_centre("left")))

    @cached_property
    def rules_broken(self):
        """The repo's own rules for a truss that can be built and will not
        ring or buckle, less the ones the frame model answers better."""
        owned = ("slope", "f1", "mass", "section envelope")
        return [r for r in structure.violations(self.truss) if r not in owned]

    @property
    def cable_reaches(self):
        return self.baseline * 500.0 + parts.CABLE_SPARE_MM <= parts.CABLE_MM

    def yaw(self, duty):
        return bar_yaw(self.model, replace(duty, tip_mass_g=self.head_g))

    @cached_property
    def axes(self):
        """{direction: unit vector in the frame model}, the bar held so that
        the cameras look level.  They look out through their collars, which is
        squarely out of one face of the triangle: two chords in front, one
        above the other, and one behind.  spine counts its y as forward, which
        is 30 degrees round from there.  How far the eyes turn is the same to
        one per cent, because a triangle bends alike every way; which push
        breaks it is not."""
        m = self.model
        at = sorted({k for q in m.members if q.tag == "platform" for k in (q.i, q.j)})
        P = m.nodes[[k for k in at if m.nodes[k, 0] < m.nodes[:, 0].mean()]]
        look = np.linalg.svd(P - P.mean(0))[2][2]
        look = look * np.sign(look @ P.mean(0))            # the collar is on the front of the bar
        bar = np.array([1.0, 0.0, 0.0])
        return {"along the bar": bar, "fore and aft": look, "up and down": np.cross(look, bar)}

    @cached_property
    def push_kg(self):
        """{direction: kg} pressed on one camera, the bar held at its middle,
        at which the first rod buckles.  Every rod is taken as hinged at its
        joints, which is the cautious reading."""
        m, at = self.model, list(self.model.faces["right"])
        out = {}
        for name, axis in self.axes.items():
            margin = np.inf
            for sign in (1.0, -1.0):
                f = np.zeros(m.n * m.DOF)
                for n in at:
                    f[n * m.DOF:n * m.DOF + 3] = sign * 9.81 / len(at) * axis
                margin = min(margin, metrics.member_margins(m, m.solve(f))["buckling_margin"])
            out[name] = margin
        return out

    # ------------------------------------------------------ what it weighs
    @cached_property
    def rods(self):
        """{diameter, mm: [cut length, mm]}: chords in one piece, the web as
        the truss cell cuts it, and the mounts' struts and the triangles that
        close the ends as the model has them."""
        out = {self.d_chord: [self.length] * 3}
        out.setdefault(self.d_diag, []).extend([self.truss.L_cut] * self.truss.n_diag)
        for m in self.model.members:
            if m.material.rho > 0 and not m.tag.startswith(("chord", "diag")):
                out.setdefault(round(sqrt(4 * m.section.A / pi) * 1e3, 2), []).append(
                    1e3 * float(np.linalg.norm(self.model.nodes[m.j] - self.model.nodes[m.i])))
        return out

    def mass(self, computer=False):
        """{what: g}"""
        out = {"carbon rods": 1e3 * self.model.structural_mass,
               "joints, thread and epoxy": self.truss.mass_joints,
               "two camera collars": 2 * self.nose.plate_g,
               "two cameras": 2 * self.camera.mass_g,
               "two cables": 2 * parts.CABLE_G,
               "cradle for the computer": parts.CRADLE_G}
        if computer:
            out["Raspberry Pi 5"] = parts.PI5_G
        return out

    # ------------------------------------------------------- what it costs
    def cost(self, n=1, computer=None):
        """{what: INR each} when parts are bought for n cameras at a time:
        rods come in packs of two, and what is left over is wasted."""
        packs = {}
        for d, cuts in self.rods.items():
            whole = parts.ROD_PACK_MM / 2
            metres = sum(1.0 / int(whole // c) for c in cuts)          # rods used, each cut from its own kind
            packs[d] = ceil(n * metres / 2 - 1e-9)
        out = {"two cameras": 2 * self.camera.inr,
               "carbon rods": round(sum(k * parts.ROD_PACK_INR[d] for d, k in packs.items()) / n),
               "two cables": 2 * parts.CABLE_INR,
               "collars, epoxy, thread, cradle": parts.SUNDRIES_INR}
        if computer:
            out["Raspberry Pi 5, " + computer] = parts.PI5_INR[computer]
        return out

    # --------------------------------------------------------- what it sees
    def reading(self, duty=HAND, sharp=False):
        """The Budget of one reading."""
        return budget(self.camera, self.baseline, self.yaw(duty), sharp=sharp)

    def error(self, Z, duty=HAND, sharp=False):
        """m, 1 sigma of one reading at range Z."""
        return self.reading(duty, sharp).error(Z)

    @property
    def label(self):
        return "%s, %.0f mm, %.0f/%.0f/%.1f/%.1f" % (self.camera.name, self.length, self.side, self.alpha, self.d_chord, self.d_diag)


# ============================================================== THE CHOOSING
SIDES, ALPHAS = (50.0, 60.0, 70.0, 85.0, 100.0), (35.0, 40.0, 45.0)


def grid(camera, length):
    """Every truss of this length that the rods on sale make."""
    ds = sorted(parts.ROD_PACK_INR)
    return [Design(camera, length, s, a, dc, dd) for s in SIDES for a in ALPHAS for dc in ds for dd in ds if dd <= dc]


def longest(camera, step=10.0):
    """mm: the longest truss the cables still reach along, for a middling
    section (the mounts' standoff hardly depends on it)."""
    L = parts.CABLE_MM * 2.0
    while not Design(camera, L, SIDES[2], ALPHAS[1], 2.0, 1.5).cable_reaches:
        L -= step
    return L


def choose(designs, Z=100.0, duty=HAND):
    """The design with the smallest error times weight, among those that can
    be built and handled.  The weight is everything that has to be carried,
    computer included: a gram saved on the bar is worth less when the rest
    is heavy."""
    ok = [d for d in designs if not d.rules_broken and d.cable_reaches and min(d.push_kg.values()) >= PUSH_KG]
    return min(ok, key=lambda d: d.error(Z, duty) * sum(d.mass(computer=True).values()), default=None)
