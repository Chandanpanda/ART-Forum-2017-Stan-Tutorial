"""What else could hold the two cameras apart: a tube, a profile, a batten.

"Why not just a carbon tube?" is the first thing a buyer asks, and "which bar
do I take for the first afternoon?" the first thing a builder does.  Both are
design.py's sum with another bar under the same two cameras.

THE SUN DECIDES.  It warms the side it shines on, that side grows, and the bar
bows.  How far is settled by two things: how much the stuff grows, and how well
the warmth gets round to the other side.  Aluminium grows a hundred times as
much as carbon and hardly bows, because it carries the warmth round.  A wooden
batten grows little and bows a lot, because it does not.  A truss has air
between its sides and rods too thin to have a warm one; it is charged with
HAND's 10 K from side to side all the same, which is one of its long rods in
the shade of something.

Every bar here is the same all along and is held in its middle, so a beam's own
formulas are exact and no frame model is needed.  check_design tries them
against one, and the sun against a wall cut into 360 pieces.

EVERY STUFF IS A TYPICAL ONE, as in spine.material.  A carbon tube is three
things here, because no shop says how its fibres lie: half of them along it and
half round, all of them along, and the lucky mixture in between that does not
grow at all, which is the best a carbon tube can be.
"""
from dataclasses import dataclass, replace
from math import pi

from spine.material import ALUMINIUM, CARBON_WRAP, Material

from . import parts
from .budget import HAND, budget

# W/m2 on the front of a level bar from a sun 35 degrees up; W/m2/K given back
# to air that hardly moves, the glow of a warm thing included; and what one side
# of a hollow bar glows at the other: 6 W/m2/K, and 4/3 of it for a dark tube
SUN_W = 700.0
AIR_W = 15.0
GLOW_W = 6.0


@dataclass(frozen=True)
class Bar:
    name:    str
    across:  float                 # mm
    wall:    float                 # mm; None if solid
    square:  bool
    stuff:   Material
    carries: float                 # W/m/K of warmth, round the bar
    takes:   float                 # of the sun's light that falls on it, the share that warms it
    inr:     int = None            # for a metre, where the price was read
    sheet:   tuple = None          # (mm2, mm4) as its maker states them, for a section that is no plain tube

    @property
    def section(self):
        """(area, m2; second moment of area, m4)"""
        if self.sheet:
            return self.sheet[0] * 1e-6, self.sheet[1] * 1e-12
        D, d = self.across * 1e-3, (self.across - 2 * self.wall if self.wall else 0.0) * 1e-3
        return ((D ** 2 - d ** 2, (D ** 4 - d ** 4) / 12) if self.square else
                (pi / 4 * (D ** 2 - d ** 2), pi / 64 * (D ** 4 - d ** 4)))

    @property
    def sunny_side_K(self):
        """How much warmer the side in the sun is, as the even slope of
        temperature across the bar that bends it as much.  What the sun leaves
        on one side goes back to the air there, across the hollow or round
        through the wall, which in a square tube is a longer way."""
        D = self.across * 1e-3
        over = (GLOW_W * 4 / 3 + (3.2 if self.square else 4.0) * self.carries * self.wall * 1e-3 / D ** 2 if self.wall else
                2 * self.carries / D)
        return self.takes * SUN_W / (AIR_W + over)

    @property
    def lit_K(self):
        """How much warmer all of it is than one like it in the shade: what it
        takes up over its width it gives back all round."""
        return self.takes * SUN_W / ((4 if self.square else pi) * AIR_W)

    def yaw(self, d, duty=HAND):
        """{cause: rad} as budget.bar_yaw gives it for a truss: the cameras of
        `d` on this bar, as far apart, held in its middle."""
        A, I = self.section
        half, g = d.baseline / 2, 9.81 * duty.manoeuvre_g
        head = (d.head_g + d.nose.plate_g) * 1e-3
        tip = (self.stuff.rho * A * g * half ** 3 / 6 + head * g * half ** 2 / 2) / (self.stuff.E * I)
        return {"its own weight": 2 * tip,
                "sun on one side": abs(self.stuff.alpha) * self.sunny_side_K / (self.across * 1e-3) * d.baseline,
                "a warmer day": 0.0}                    # it only gets longer

    def reading(self, d, sharp=False):
        """The Budget of `d`'s cameras on this bar."""
        return budget(d.camera, d.baseline, self.yaw(d), sharp=sharp)

    def grams(self, d):
        """The camera `d` with this bar for its truss, computer left out."""
        truss = ("carbon rods", "joints, thread and epoxy")
        return self.stuff.rho * self.section[0] * d.baseline * 1e3 + sum(g for what, g in d.mass().items() if what not in truss)


# all the fibres along the tube, as TAP Plastics' sheet has their pultruded ones.  Warmth travels along carbon fibres
# and hardly across them: 3.5 and 0.8 W/m/K (PMC6480929, table 1)
DRAWN = Material(name="pultruded carbon tube", E=134e9, G=5.0e9, rho=1500.0, alpha=-0.2e-6)
FIBRES = {"half of them round it": dict(stuff=CARBON_WRAP, carries=(3.5 + 0.8) / 2, takes=0.9),
          "all along it": dict(stuff=DRAWN, carries=0.8, takes=0.9),
          "a mixture that never grows": dict(stuff=replace(DRAWN, alpha=0.0), carries=0.8, takes=0.9)}


def tube(size, fibres="all along it", inr=None):
    """A carbon tube, (outer, inner) mm, its fibres lying as FIBRES has it."""
    return Bar("carbon tube %g x %g" % size, size[0], (size[0] - size[1]) / 2, False, inr=inr, **FIBRES[fibres])


# the shop's own: of the wound ones it is not known how the fibres lie
WOUND = [tube(s, "half of them round it", inr) for s, inr in parts.WOUND_INR.items()]
PULTRUDED = [tube(s, inr=inr) for s, inr in parts.DRAWN_INR.items()]
# item's data sheet for the same profile: 1.8 cm2, 0.72 cm4.  The wall is the one that gives a square tube that area
PROFILE = Bar("aluminium profile 20 x 20", 20.0, 2.6, True, ALUMINIUM, 200.0, 0.4, parts.PROFILE_INR, (180.0, 7200.0))
SQUARE_TUBE = Bar("aluminium square tube 25 x 1.5", 25.0, 1.5, True, ALUMINIUM, 200.0, 0.4)
# along the grain, Wood Handbook (FPL-GTR-282) chapter 4; and plumbing pipe
BATTEN = Bar("pine batten 25 x 25", 25.0, None, True, Material(name="pine", E=10e9, G=0.7e9, rho=450.0, alpha=4e-6), 0.12, 0.6)
PIPE = Bar("PVC pipe 32", 32.0, 2.0, False, Material(name="PVC", E=3e9, G=1.1e9, rho=1400.0, alpha=70e-6), 0.16, 0.6)
