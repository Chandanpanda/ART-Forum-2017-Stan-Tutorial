"""The easy bar: two carbon tubes as the shop sells them, one behind the other,
in three printed blocks.

WHY TWO.  What spoils a range is the cameras turning towards or away from each
other, and that is the bar bending in the level plane, front to back.  One tube
bends that way as easily as any other, by its own thickness (bars.py).  Two of
them, held square by a stiff block at each camera and one in the middle, can
turn a camera only if one of them grows longer than the other, and carbon hardly
grows along its fibres.  Up and down they are just two tubes and sag like them.
That rolls one picture against the other, which the program sees and takes out.

THE CAMERA STANDS HALFWAY BETWEEN THEM.  Printed plastic grows three hundred
times as much as the tubes.  A block that warms up pushes them apart, and
between them it bends, one way in front and the other way behind.  Just in the
middle it stays square.  Beside the back tube, where there is more room for a
cable, its own warmth alone would turn a camera by more than the walk that
calibrates it leaves.

WHY NOT ALWAYS.  It sees as well as the first truss bar to a tenth, takes the
same push, and weighs twice as much.  What it saves is the work: nothing is cut,
nothing is tied, and there are eight rings to glue instead of forty-nine ties.

The camera looks out over the front tube, which takes the knocks.  Its cable
lies between that and the wall the camera is screwed to, is folded once to run
backwards and goes up into the camera's socket.  The computer lies flat over
the middle, and a tripod screws in underneath it.

Every place and size below is worked out from the tubes, the camera's board, the
cable and the Pi.  scripts/stereo/check_tubebar.py tries them.
"""
from dataclasses import dataclass, replace
from functools import cached_property
from math import ceil, pi, radians, sqrt, tan

import numpy as np

from spine import metrics
from spine.model import Member, Model, PointMass, Section
from truss.spec import Module2, Payload

from . import bars, parts
from .budget import HAND, bar_yaw
from .design import Design
from .firstbar import (BOARD_BACK_MM, CAMERA_SOCKET, CAMERA_WARM_K, COMPUTER_WARM_K, MM, PETG, PETG_G_MM3, PI_BOARD, PI_HOLES, PI_PAD, PI_SOCKET_APART,
                       PI_SOCKET_UP, PI_SOCKETS, PI_T, PI_TALLEST, PI_UNDER, PILOT_D, RIBBON_SPARE_MM, RIBBON_W, SCREW_MM, X, Y, Z, FirstBar, carried)
from .printed import WALL_MM, Part, Prism, box, disc, octagon

BORE_MM = 0.3                      # wider than the tube, a printed bore that it slides through and glue fills
PLATE_MM = 1.5 * WALL_MM           # a flat wall that carries something: six lines of the nozzle
BEND_MM = 3.0                      # how tightly a flat cable is bent
SEES_MM = 1.0                      # and how close to anything else it lies
CLEAR_DEG = 3.0                    # more than the camera sees, all round
# a tripod's 1/4 inch nut: across its flats, its thickness, the hole for the screw
NUT = (11.11, 5.56, 6.8)
INFILL = 0.2                       # of what is thicker than two walls, the share that is plastic
# N/mm2.  A tube all of whose fibres run along it splits between them before they snap, and a print is good for half of
# what the plastic is [VERIFY all three]; a solid rod is counted on for more (firstbar.ROD_MPA)
TUBE_MPA, SPLIT_MPA, PRINT_MPA = 400.0, 30.0, 25.0
BLACK = 0.9                        # of the sun's light, what a black print takes up
GLUE_G, FIXINGS_G = 0.3, 5.0       # epoxy to a ring; a nut and a dozen small screws


@dataclass(frozen=True)
class Beam(Section):
    """A printed bar w by h, metres, and `twist`, the moment that twists it
    over the shear it makes, m3."""
    w:     float = 0.0
    h:     float = 0.0
    twist: float = 0.0

    @staticmethod
    def of(w, h, wall=None):
        """mm; `wall`: with walls that thick round a loose filling."""
        w, h, t = w * MM, h * MM, (wall or 0.0) * MM
        a, b = max(w, h), min(w, h)
        if wall is None:
            J, twist = a * b ** 3 / 3 * (1 - 0.63 * b / a), a * b ** 2 / (3 + 1.8 * b / a)
            u, v, shear = 0.0, 0.0, (5 / 6 * w * h,) * 2
        else:
            u, v, ring = w - 2 * t, h - 2 * t, (w - t) * (h - t)                       # Bredt's thin-walled box
            J, twist, shear = 2 * t * ring ** 2 / (w + h - 2 * t), 2 * ring * t, (5 / 3 * t * w, 5 / 3 * t * h)
        Iy, Iz = (w * h ** 3 - u * v ** 3) / 12, (h * w ** 3 - v * u ** 3) / 12
        return Beam("printed %.0f x %.0f mm" % (w / MM, h / MM), w * h - u * v, Iy, Iz, J, Iy + Iz, shear, w, h, twist)


@dataclass(frozen=True)
class TubeBar:
    """x along the bar from its left end, y the way the cameras look, z up,
    from the middle between the tubes' axes.  Millimetres."""
    camera: parts.Camera
    size:   tuple                  # a tube's outside and inside
    apart:  float                  # the tubes' axes, front to back
    block:  float                  # how much of the bar a camera's block takes
    web:    float = PLATE_MM       # and how thick its flat part is, between the tubes
    beside: float = 0.0            # the middle of a camera's wall, from halfway between the tubes

    length = parts.ROD_PACK_MM / 2
    LEAVES = (0, 0, 1), (1, 0, 0)                                             # how a cable leaves the Pi: which way, and where its contacts face
    hole_z, board_z = FirstBar.hole_z, FirstBar.board_z                       # a camera's screw holes and its board's edges, from the lens up
    reading, error = Design.reading, Design.error

    @staticmethod
    def of(camera=parts.MODULE_2, size=min(parts.DRAWN_INR)):
        """The smallest there can be, which is also the best for its weight: a
        cable has to lie between a camera's socket and the grip on the front
        tube, and a block to stand behind all four holes of a camera's board."""
        b = TubeBar(camera, size, 0.0, float(ceil(Module2.HOLE_PITCH[0] + Module2.HOLE_PAD)))
        return replace(b, apart=float(ceil(2 * (b.lie_y + RIBBON_W / 2 + SEES_MM + b.ring))))

    # --------------------------------------------------------- front to back
    @property
    def bore(self):
        return (self.size[0] + BORE_MM) / 2

    @property
    def ring(self):
        """The outside of a block's grip on a tube, from the tube's axis."""
        return self.bore + WALL_MM

    @property
    def wall_y(self):
        """The front of the wall a camera is screwed to.  `beside`: how far it
        stands from halfway between the tubes, which is 0 for a reason."""
        return PLATE_MM / 2 + self.beside

    @property
    def board_y(self):
        return self.wall_y + BOARD_BACK_MM

    @property
    def socket_y(self):
        """Where a cable goes up into the socket on the back of the board."""
        return self.board_y - CAMERA_SOCKET[2] / 2

    @property
    def lie_y(self):
        """The middle of a cable where it arrives, before it is folded."""
        return self.socket_y + BEND_MM + RIBBON_W / 2

    # --------------------------------------------------------- along and up
    @cached_property
    def lens_z(self):
        """High enough to see over the front tube and its grip."""
        grip = octagon(self.apart / 2 - self.board_y - Module2.PCB_T, 0, 2 * self.ring)
        return float((grip[:, 1] + grip[:, 0] * tan(radians(Module2.FOV[1] / 2 + CLEAR_DEG))).max())

    @property
    def lie_z(self):
        """A cable's own height where it lies on a block."""
        return self.web / 2 + 0.5

    @property
    def pi_z(self):
        """The underside of the computer's board: above the block by what it
        has underneath, and half a millimetre."""
        return self.ring + PI_UNDER + 0.5

    def on_pi(self, across, up, out=0.0):
        """(x, y, z) of a place on the Pi, given as its drawing does: mm from
        its lower left corner, and out from the side its parts are on.  That
        side is up and its power goes in from behind.  Its two camera sockets
        are over the middle of the bar."""
        return np.array([self.length / 2 + across - PI_SOCKETS[0], up - PI_BOARD[1] / 2, self.pi_z + PI_T + out])

    def ribbon(self, side, reach=None):
        """(n, 3) mm: the way a camera's cable runs, end to end: up out of the
        nearer of the Pi's two sockets, over whatever stands on the Pi beside
        it, straight to the camera's block, flat along that, folded there to
        run backwards and up into the camera."""
        way, far = (1, PI_BOARD[0] + 3.0) if side == "right" else (-1, -3.0)
        socket, over = PI_SOCKETS[0] + way * PI_SOCKET_APART / 2, (PI_TALLEST if side == "right" else PI_SOCKET_UP) + 2.0
        x, up = self.length / 2 + way * (self.reach if reach is None else reach), PI_SOCKETS[1]
        return np.array([self.on_pi(socket, up, 1.0), self.on_pi(socket, up, over), self.on_pi(far, up, over), (x - way * self.block / 2, self.lie_y, self.lie_z), (x, self.lie_y, self.lie_z), (x, self.socket_y, self.lie_z),
                         (x, self.socket_y, self.lens_z + self.board_z[0] + 4.0)])

    def slack(self, side, reach=None):
        """mm of cable left over, half a twist taken off where it needs one"""
        legs = np.linalg.norm(np.diff(self.ribbon(side, reach), axis=0), axis=1)
        run = float(legs[2]) - RIBBON_W
        twist = run - sqrt(run ** 2 - (pi * RIBBON_W / 2) ** 2) if self.arrives(side, reach) < 0 else 0.0
        return parts.CABLE_MM - float(legs.sum()) - twist

    def arrives(self, side, reach=None):
        """1 if a cable with its contacts on one side at both ends reaches its
        camera with them towards the board, where they belong, or -1.  At the
        Pi they face the network socket."""
        return int(np.sign(carried(self.ribbon(side, reach), *self.LEAVES)[Y]))

    @cached_property
    def reach(self):
        """From the bar's middle to a lens: as far as both cables go."""
        r = parts.CABLE_MM
        while min(self.slack(s, r) for s in ("left", "right")) < RIBBON_SPARE_MM:
            r -= 1.0
        return r

    @property
    def lenses(self):
        return {"left": self.length / 2 - self.reach, "right": self.length / 2 + self.reach}

    @property
    def baseline(self):
        return 2 * self.reach * MM

    # =============================================================== PRINTED
    # Each lies on the printer's bed so that what it has to carry pulls along
    # its layers and not one off the other.
    def _grips(self, lo, hi):
        """Round both tubes, with flat undersides so that a block stands."""
        return [Prism(X, lo, hi, octagon(k * self.apart / 2, 0, 2 * self.ring)) for k in (-1, 1)]

    def _bores(self):
        return tuple(Prism(X, -self.length, self.length, disc(k * self.apart / 2, 0, 2 * self.bore)) for k in (-1, 1))

    @cached_property
    def camera_block(self):
        """x along the bar from the lens, y forward, z up from the tubes' axes.
        One outline pushed through: two grips, a web between them and the
        camera's wall; and a pillar behind each of the board's holes.  It is
        printed standing on its end, so the pillars grow out of the wall at 45
        degrees."""
        half, h, w = self.block / 2, Module2.HOLE_PITCH[0] / 2, Module2.HOLE_PAD / 2
        rows, y0, y1 = [self.lens_z + z for z in self.hole_z], self.wall_y, self.board_y

        def pillar(x):
            """From above: it leans on the wall, or on the bed if that is nearer."""
            foot = max(x - w - BOARD_BACK_MM, -half)
            low = y1 - (x - w - foot)                                                  # as far out as the bed itself holds it
            q = [(foot, y0), (x + w, y0), (x + w, y1), (x - w, y1)] + ([(foot, low)] if y0 + 0.01 < low < y1 - 0.01 else [])
            return np.array(q)

        solid = self._grips(-half, half)
        solid += [Prism(X, -half, half, box(-self.apart / 2, self.apart / 2, -self.web / 2, self.web / 2)),
                  Prism(X, -half, half, box(y0 - PLATE_MM, y0, 0, rows[1] + w))]
        solid += [Prism(Z, z - w, z + w, pillar(x)) for z in rows for x in (-h, h)]
        screws = [Prism(Y, y1 + Module2.PCB_T - SCREW_MM - 1.0, y1 + 1.0, disc(z, x, PILOT_D)) for x in (-h, h) for z in rows]
        return Part("camera block", tuple(solid), (*self._bores(), *screws), up=X)

    @cached_property
    def spans(self):
        """The two stretches of the middle block that grip the tubes, x from
        the bar's middle: under the Pi's further holes; and the beam across,
        under the nearer ones and as far to the other side of the tripod's
        nut, so that it does not rock on a tripod."""
        near, far = (PI_HOLES[k][0] - PI_SOCKETS[0] for k in (1, 0))
        w = PI_PAD / 2
        return (far - w, far + w), (-near - w, near + w)

    @property
    def rail(self):
        """How wide the two strips are that join them, under the tubes: from
        the inside of the Pi's posts to the tubes' axes."""
        return self.apart / 2 - (PI_HOLES[2][1] - PI_BOARD[1] / 2 - PI_PAD / 2)

    @cached_property
    def middle_block(self):
        """x along the bar from its middle, y forward, z up from the tubes'
        axes.  A beam from tube to tube with the tripod's nut let into it, and
        two strips under the tubes that carry a second pair of grips; a post
        behind each of the Pi's holes.  It is printed as it lies, and the beam
        is filled only loosely."""
        s, r, side = self.apart / 2, self.ring, PI_HOLES[2][1] - PI_BOARD[1] / 2
        (a, b), (c, d) = self.spans
        posts = [(x, k * side) for x in ((a + b) / 2, d - PI_PAD / 2) for k in (-1, 1)]
        solid = [*self._grips(a, b), *self._grips(c, d), Prism(X, c, d, box(-s, s, -r, r)), Prism(X, a, b, box(-s, s, -r, PLATE_MM - r))]
        solid += [Prism(X, a, d, box(*sorted((k * s, k * (s - self.rail))), -r, PLATE_MM - r)) for k in (-1, 1)]
        solid += [Prism(Z, -r, self.pi_z, disc(*q, PI_PAD)) for q in posts]
        t = pi / 3 * (np.arange(6) + 0.5)                                              # two flats of the nut look along the bar
        holes = [Prism(Z, PLATE_MM - r, self.length, (NUT[0] + BORE_MM) / sqrt(3) * np.stack([np.cos(t), np.sin(t)], 1)), Prism(Z, -self.length, self.length, disc(0, 0, NUT[2]))]
        holes += [Prism(Z, self.pi_z + PI_T - SCREW_MM - 1.0, self.pi_z + 1.0, disc(*q, PILOT_D)) for q in posts]
        return Part("middle block", tuple(solid), (*self._bores(), *holes), up=Z)

    # ====================================================== THE FRAME IT MAKES
    def framed(self, petg=PETG, tube=bars.DRAWN):
        """The tubes, the printed beams they are glued into, and a wall on each
        of the outer two with a camera on it, held by the tripod's nut."""
        s, inner = self.apart / 2, self.apart / 2 - self.ring
        nodes, members, masses, faces = [], [], [], {}

        def node(x, y, z=0.0):
            nodes.append(np.array([x, y, z]) * MM)
            return len(nodes) - 1

        def join(i, j, section, tag, m=petg):
            members.append(Member(i, j, section, m, tag=tag))

        (a, b), (c, d) = self.spans
        middle, far = self.length / 2, self.length / 2 + (a + b) / 2
        xs = np.unique(np.round([0.0, self.length, middle, far, *self.lenses.values(), *np.linspace(0, self.length, 21)], 4))
        on = {}
        for side in (-1, 1):
            ids = [node(x, side * s) for x in xs]
            on.update({(side, x): k for x, k in zip(xs, ids)})
            for i, j in zip(ids, ids[1:]):
                join(i, j, Section.tube(self.size[0] * MM, (self.size[0] - self.size[1]) / 2 * MM), "tube", tube)
        at = lambda side, x: on[side, round(x, 4)]
        nut, under = node(middle, 0.0), PLATE_MM / 2 - self.ring
        faces["mount"] = [nut]
        strip = []
        for side in (-1, 1):
            grip = node(middle, side * inner)
            join(at(side, middle), grip, Beam.of(d - c, 2 * self.ring), "grip"), join(grip, nut, Beam.of(d - c, 2 * self.ring, WALL_MM), "beam")
            y = side * (s - self.rail / 2)
            two = [node(x, y, under) for x in (middle, far)]
            join(grip, two[0], Beam.of(d - c, PLATE_MM), "strip"), join(*two, Beam.of(self.rail, PLATE_MM), "strip")
            join(at(side, far), two[1], Beam.of(b - a, 2 * self.ring), "strip")
            strip.append(two[1])
        join(*strip, Beam.of(b - a, PLATE_MM), "strip")
        for name, x in self.lenses.items():
            foot, face, eye = node(x, self.beside), node(x, self.beside, self.lens_z), node(x, self.board_y, self.lens_z)
            for side in (-1, 1):
                grip = node(x, side * inner)                                   # the web is free from grip to grip
                join(at(side, x), grip, Beam.of(self.block, 2 * self.ring), "grip"), join(grip, foot, Beam.of(self.block, self.web), "web")
            join(foot, face, Beam.of(PLATE_MM, self.block), "wall"), join(face, eye, Beam.of(self.block, Module2.HOLE_PAD), "pillars")
            masses.append(PointMass.box(eye, (self.camera.mass_g + Payload.HEAD_EXTRA) * 1e-3, [v * MM for v in Module2.BOX]))
            masses.append(PointMass(foot, (self.block_g + 2 * GLUE_G) * 1e-3))
            faces[name] = [eye]
        m = Model(nodes, members, masses, faces, self.label, (self.apart + self.size[0]) * MM)
        m.fix(faces["mount"])
        return m

    @cached_property
    def model(self):
        return self.framed()

    @property
    def tube(self):
        return bars.tube(self.size)

    # ------------------------------------------------- what moves the cameras
    def warmth(self, m=None):
        """{cause: rad} by which the cameras turn against each other.  The sun
        in front, as low as the tubes: it warms the front tube, and that more
        on its front, and what is black and printed as far back as the
        cameras' walls, while the middle block lies in the computer's shade.
        Cameras that warm their blocks, and a computer that warms the middle
        one and the tubes in it, each twice as much in front as behind."""
        m, s = self.model if m is None else m, self.apart / 2 * MM
        turned = lambda hot: abs(metrics.relative_pose(m, m.solve(m.thermal_load(hot))).yaw)
        t, D, middle = self.tube, self.size[0] * MM, self.length / 2 * MM
        front, printed = lambda p: p[Y] > s - D, lambda p: abs(p[Y]) < s - 1e-6
        ends, half = lambda p: abs(p[X] - middle) > PI_BOARD[0] * MM, lambda p: 1.0 if p[Y] > self.beside * MM + 1e-6 else 0.5
        lit = BLACK * bars.SUN_W / (2 * bars.AIR_W)
        under = [self.on_pi(x, 0)[X] * MM for x in (0, PI_BOARD[0])]

        def sun(p):
            if printed(p):
                return lit if ends(p) and half(p) == 1.0 else 0.0
            return t.lit_K + t.sunny_side_K * (p[Y] - s) / D if front(p) else 0.0

        return {"sun on one side": turned(sun), "warm cameras": turned(lambda p: CAMERA_WARM_K * half(p) if printed(p) and ends(p) else 0.0),
                "warm computer": turned(lambda p: COMPUTER_WARM_K * half(p) if under[0] < p[X] < under[1] else 0.0)}

    def yaw(self, duty=HAND):
        return {**bar_yaw(self.model, replace(duty, tip_mass_g=0.0)), **self.warmth()}

    def droop(self, m=None):
        """rad: how far one picture is rolled against the other by the bar's
        own weight, held level."""
        m = self.model if m is None else m
        return abs(metrics.relative_pose(m, m.solve(m.accel_load((0, 0, 1), 9.81))).roll)

    axes = FirstBar.axes

    def breaks_at(self, m=None):
        """{direction: (kg, what gives)} pressed on one camera, the bar held
        by the tripod's nut alone: the first tube to split or snap, or the
        first print to break, bent, pulled and twisted at once."""
        m = self.model if m is None else m
        eye, out = m.faces["right"][0], {}
        for name, axis in self.axes.items():
            f = np.zeros(m.n * m.DOF)
            f[eye * m.DOF:eye * m.DOF + 3] = 9.81 * axis
            u, worst = m.solve(f), (np.inf, "")
            for q in m.members:
                e, s = np.abs(FirstBar.end_forces(m, q, u)).reshape(2, 6).max(0), q.section
                if q.tag == "tube":
                    R = self.size[0] / 2 * MM
                    got = max((e[0] / s.A + np.hypot(e[4], e[5]) * R / s.Iy) / TUBE_MPA, e[3] * R / s.J / SPLIT_MPA)
                else:
                    got = np.hypot(e[0] / s.A + e[4] * s.h / 2 / s.Iy + e[5] * s.w / 2 / s.Iz, sqrt(3) * e[3] / s.twist) / PRINT_MPA
                worst = min(worst, (1e6 / max(got, 1e-9), "a tube gives" if q.tag == "tube" else "the print breaks, %s" % q.tag))
            out[name] = worst
        return out

    @cached_property
    def push_kg(self):
        return {k: kg for k, (kg, _) in self.breaks_at().items()}

    @property
    def finger_kg(self):
        """kg pressed on one tube, sideways, halfway between two blocks."""
        return 4 * TUBE_MPA * self.tube.section[1] * 1e12 / (self.size[0] / 2) / self.reach / 9.81

    # ================================================= WHAT IT WEIGHS AND COSTS
    @cached_property
    def block_g(self):
        return self.camera_block.plastic(1) * PETG_G_MM3

    @cached_property
    def middle_g(self):
        return self.middle_block.plastic(INFILL) * PETG_G_MM3

    def mass(self, computer=False):
        """{what: g}"""
        out = {"two carbon tubes": 2 * self.tube.stuff.rho * self.tube.section[0] * self.length,
               "two camera blocks": 2 * self.block_g, "middle block": self.middle_g,
               "two cameras": 2 * self.camera.mass_g, "two cables": 2 * parts.CABLE_G, "epoxy, screws and the tripod nut": 8 * GLUE_G + FIXINGS_G}
        if computer:
            out["Raspberry Pi 5"] = parts.PI5_G
        return out

    def cost(self, computer=None):
        """{what: INR}"""
        out = {"two cameras": 2 * self.camera.inr, "carbon tubes": round(2 * parts.DRAWN_INR[self.size]), "two cables": 2 * parts.CABLE_INR,
               "plastic, epoxy, screws": parts.SUNDRIES_INR}
        if computer:
            out["Raspberry Pi 5, " + computer] = parts.PI5_INR[computer]
        return out

    @property
    def label(self):
        return "%s, two tubes %g x %g, %g mm apart, blocks %g mm, web %g" % (self.camera.name, *self.size, self.apart, self.block, self.web)
