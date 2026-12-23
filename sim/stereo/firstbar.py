"""The first bar: the in-stock truss as one person glues it at a table.

design.Design is the truss the cell in sim/truss would make: diagonals mitred
to butt against the chords, bands wound by a ring, and at each end a six-strut
nose round a laser-cut collar.  Nobody makes the first one that way.  This is
the same bar, the same triangle of the same two rods, with every joint a LAP:
the thin rod lies across the outside of the two thick ones, tied and glued.  A
lap forgives what a mitre does not.  A rod cut two millimetres long sticks out
two millimetres.

WHAT THE LAP COSTS is that the web's pull no longer goes through the chords'
axes, and that is worked out here rather than waved at: every crossing is a
blob of epoxy with its own stiffness, standing the thin rod off the thick one.

THE CAMERA STANDS ON TWO SHORT RODS, the rungs, laid across the front pair,
one behind each column of the board's holes, with a small printed plate
between.  Printed plastic grows two hundred times as much as carbon when a
camera warms it, and two rules come of that:

  * THE RUNGS ARE THE THICK ROD.  The plate sits in front of them, so when it
    grows it pushes them apart off their own middles and twists them, one each
    way, and the camera turns by whatever the two do not cancel.  A rod twice
    as thick twists a sixteenth as far.  `of` tries both and the frame model
    decides.
  * NOTHING WARM IS GLUED TO TWO PLACES ALONG A CHORD.  The computer runs
    hotter than the cameras.  It sits on two brackets, one tied on tight and
    the other so that it slips.

ALL THREE FACES ARE THE SAME JOB.  Face by face, going round the bar, the
zigzag starts from the chord the last face ended its section on, so a bar that
is always rolled the same way in its stands always shows the same picture.  No
two faces have a joint at the same place on a chord, so no crossing ever has
more than two tips to tie.

The camera plate, the computer's brackets and the stands are worked out from
the rods, the camera board and the Pi.  scripts/stereo/check_firstbar.py tries
it all, with rods laid a couple of millimetres wrong too.
"""
from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import atan, atan2, ceil, cos, degrees, floor, pi, sin, sqrt, tan

import numpy as np

from spine import frame, material, metrics
from spine.model import Member, Model, PointMass, Section
from truss.spec import Module2, Stock

from . import parts
from .budget import HAND
from .chosen import IN_STOCK
from .design import PUSH_KG, Design
from .printed import WALL_MM, Part, Prism, box, disc, octagon, slot

MM = 1e-3
X, Y, Z = 0, 1, 2

# ================================================================= HAND WORK
LASH_MM = 4.0                      # along the chord, a joint tied by hand: half a dozen turns, crossed
SLIP_MM = 1.0                      # 1 sigma of where a hand puts a rod against its mark [VERIFY on the first bar]
LUMP_MM = 1.5                      # how far a glued and tied joint may stand proud of the rods in it
RIBBON_SPARE_MM = 10.0             # of slack in a camera cable: a taut one works loose in its socket
FINGER_KG = 0.1                    # what a rod is pressed with while it is being tied

# ================================================================= MATERIALS
EPOXY = material.Material("epoxy at a crossing", E=3.0e9, G=1.1e9, rho=0.0, alpha=0.0)
# [VERIFY] from the class of plastic, not from a part; check_firstbar halves and doubles it
PETG = material.Material("PETG as printed", E=2.0e9, G=0.7e9, rho=0.0, alpha=60e-6)
FR4 = material.Material("circuit board", E=Module2.PCB_E * 1e6, G=5.0e9, rho=0.0, alpha=14e-6)
PETG_G_MM3 = 1.27e-3
# N/mm^2, the bending strength of a pultruded rod: shops quote 1200 and up,
# and a hand-sanded one with a nick in it is not what they tested [VERIFY]
ROD_MPA = 1000.0
# above the bar they are on, once they have run for a while [VERIFY both]
CAMERA_WARM_K, COMPUTER_WARM_K = 25.0, 30.0

# ================================================================== HARDWARE
FIT_MM = 0.2                       # wider than the rod, a printed groove for one
SCREW_D, SCREW_MM, PILOT_D = 2.0, 6.0, 1.6      # M2 x 6 cuts its own thread; one kind holds the cameras and the Pi
TIE = (3.0, 1.6)                   # mm, the passage of a 2.5 mm cable tie
BOARD_BACK_MM = 5.0                # behind the camera's board: its ribbon socket stands 3 proud [VERIFY]
CAMERA_SOCKET = (22.0, 6.0, 3.0)   # mm, that socket: across, up from the board's edge, proud [VERIFY]
RIBBON_W = 16.0                    # mm, 15 ways at 1 mm
# The Pi 5, off its drawing: outline, holes from the lower left corner
PI_BOARD = (85.0, 56.0)
PI_HOLES = ((3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5))
PI_PAD, PI_T, PI_UNDER, PI_TALLEST = 6.0, 1.6, 2.5, 16.0        # mm: the bare ring round a hole, the board, what it has below and above
PI_SOCKETS, PI_SOCKET_APART, PI_SOCKET_UP = (51.0, 10.0), 7.2, 5.6      # the middle of its two camera sockets, between them, and how tall [VERIFY, off photographs]
PLUG_MM = 13.0                     # a USB-C plug with a bend in it, from the Pi's edge down [VERIFY]; a straight one and its cable want 35


def carried(path, way, facing):
    """Where the contacts of a flat cable face when it has gone along `path`,
    (n, 3), having left along `way` with them facing `facing`.  A bend carries
    them round; a fold, which turns the cable within its own plane, turns it
    over."""
    way, facing = np.array(way, float), np.array(facing, float)
    for leg in np.diff(path, axis=0):
        if leg.any():
            new = leg / np.linalg.norm(leg)
            if abs(new @ np.cross(way, facing)) > sqrt(0.5):
                facing = -facing
            else:
                c = np.cross(way, new)
                facing = facing + np.cross(c, facing) + np.cross(c, np.cross(c, facing)) / (1 + way @ new)
            way = new
    return facing


# ============================================================== WHAT IS LAID
@dataclass(frozen=True)
class Rod:
    """One rod as it lies on the bar, mm.  `a` and `b` are (chord, x) where
    its axis passes over a chord's; p0 and p1 are its cut ends."""
    kind: str                      # chord | web | rung | tie
    face: str
    a:    tuple
    b:    tuple
    d:    float
    p0:   np.ndarray
    p1:   np.ndarray

    @property
    def cut(self):
        return float(np.linalg.norm(self.p1 - self.p0))


@dataclass(frozen=True)
class FirstBar(Design):
    """A Design built by hand: x along the bar from its left end, y the way
    the cameras look, z up, the triangle's middle on the axis."""
    bays:   int = 0                # to a face, and even: a face ends as it began
    d_rung: float = 0.0            # mm, the rods the cameras stand on

    LEAVES = (0, 1, 0), (-1, 0, 0)                                            # how a cable leaves the Pi: which way, and where its contacts face

    # -------------------------------------------------------- how it is chosen
    @staticmethod
    def of(d):
        """The bar for a Design's camera, triangle and rods.  As long as the
        camera cables reach, in bays of a whole number of millimetres, since
        somebody has to mark them; with the fewest bays that still take
        PUSH_KG on one camera from any side; and with its cameras on
        whichever of the two rods makes the smaller error for its weight."""
        for n in range(6, 40, 2):
            pitch = floor(2 * (parts.CABLE_MM - parts.CABLE_SPARE_MM - RIBBON_SPARE_MM) / n)
            length = n * pitch + 2 * FirstBar.end(d.d_chord)
            two = [FirstBar(d.camera, length, d.side, degrees(atan(d.side / pitch)), d.d_chord, d.d_diag, n, r) for r in {d.d_chord, d.d_diag}]
            two = [b for b in two if min(b.push_kg.values()) >= PUSH_KG]
            if two:
                return min(two, key=lambda b: b.error(100.0) * sum(b.mass(computer=True).values()))
        raise ValueError("no number of bays makes these rods strong enough")

    @staticmethod
    def end(d_chord):
        """mm of chord beyond the lens: the outer rung, its tie, and one rod's
        thickness for the tie to hold on to."""
        return Module2.HOLE_PITCH[0] / 2 + LASH_MM / 2 + d_chord

    # ------------------------------------------------------------- the section
    CHORDS = ("top", "bottom", "back")
    FACES = {"front": ("top", "bottom"), "under": ("bottom", "back"), "over": ("back", "top")}

    @cached_property
    def at(self):
        """{chord: (y, z)}"""
        R = self.side / sqrt(3.0)
        return {"top": np.array([R / 2, self.side / 2]), "bottom": np.array([R / 2, -self.side / 2]), "back": np.array([-R, 0.0])}

    def out(self, face):
        """The unit (y, z) a face looks along."""
        m = sum(self.at[c] for c in self.FACES[face])
        return m / np.linalg.norm(m)

    # -------------------------------------------------------- along the length
    @property
    def pitch(self):
        return (self.length - 2 * self.end(self.d_chord)) / self.bays

    @cached_property
    def lenses(self):
        e = self.end(self.d_chord)
        return {"left": e, "right": self.length - e}

    @cached_property
    def stations(self):
        """The marks: x of every joint, on every chord alike.  The first and
        the last are abreast of the lenses, so the chords are held there."""
        return self.lenses["left"] + np.arange(self.bays + 1) * self.pitch

    @property
    def past(self):
        """How far a tip goes past the axis of the rod it lies on, mm."""
        return self.d_chord

    def lean(self, run, side=None):
        return atan2(self.side if side is None else side, run)

    @cached_property
    def beside(self):
        """How far from its mark a diagonal crosses the chord, mm: far enough
        that the two tips at a mark leave one rod's thickness between them."""
        g = 0.0
        for _ in range(60):
            a = self.lean(self.pitch - 2 * g)
            g = self.past / tan(a) + self.d_diag / 2 * sin(a) + self.d_diag / 2
        return g

    def _lap(self, kind, face, a, b, d):
        """A rod laid across the outside of two chords."""
        pa, pb = (np.array([x, *(self.at[c] + self.out(face) * (self.d_chord + d) / 2)]) for c, x in (a, b))
        across = np.linalg.norm(pb[1:] - pa[1:])
        over = (pb - pa) * self.past / across
        return Rod(kind, face, a, b, d, pa - over, pb + over)

    @cached_property
    def rods_laid(self):
        """Every rod of the bar, in the order it goes on."""
        out = [Rod("chord", "", (c, 0.0), (c, self.length), self.d_chord, np.array([0.0, *self.at[c]]), np.array([self.length, *self.at[c]]))
               for c in self.CHORDS]
        x, g, h, d = self.stations, self.beside, Module2.HOLE_PITCH[0] / 2, self.d_diag
        for face, (p, q) in self.FACES.items():
            web = []
            for i in range(self.bays):
                c0, c1 = (p, q) if i % 2 == 0 else (q, p)
                web.append([c0, x[i] + g, c1, x[i + 1] - g])
            if face == "front":
                # it starts beside the inner rung, not under the camera
                a = self.lean(self.pitch)
                for _ in range(60):
                    s = self.lenses["left"] + h + self.d_rung / 2 + d + self.past / tan(a) + d / 2 * sin(a)
                    a = self.lean(x[1] - g - s)
                web[0][1], web[-1][3] = s, self.length - s
            out += [self._lap("web", face, (c0, a), (c1, b), d) for c0, a, c1, b in web]
            if face == "front":
                out += [self._lap("rung", face, (p, xl + s * h), (q, xl + s * h), self.d_rung) for xl in self.lenses.values() for s in (-1, 1)]
            if face == "over":
                # the one front chord no diagonal of the back two faces holds at its end; where a diagonal would end if there were one more bay
                t = x[0] - g
                out += [self._lap("tie", face, (p, t), (q, t), d) for t in (t, self.length - t)]
        return tuple(out)

    def of_kind(self, *kinds):
        return [r for r in self.rods_laid if r.kind in kinds]

    def slipped(self, rng, sigma=SLIP_MM):
        """The same bar with every thin rod laid a little wrong."""
        out = []
        for r in self.rods_laid:
            if r.kind == "chord":
                out.append(r)
                continue
            u, v = np.clip(rng.normal(0, sigma, 2), -2 * sigma, 2 * sigma)
            if r.kind == "rung":
                v = u                                # the camera plate holds a pair of rungs parallel
            out.append(self._lap(r.kind, r.face, (r.a[0], r.a[1] + u), (r.b[0], r.b[1] + v), r.d))
        return tuple(out)

    # ------------------------------------------------------- the frame it makes
    # A picture is the right way up when the camera's ribbon hangs down, and
    # the drawing truss.spec reads has the ribbon's edge at the top
    @property
    def hole_z(self):
        """The board's two rows of holes, mm above the lens."""
        return tuple(sorted({Module2.LENS_UP - z for _, z in Module2.holes()}))

    @property
    def board_z(self):
        """The board's lower and upper edge, mm above the lens."""
        return Module2.LENS_UP - Module2.BOX[2] / 2, Module2.LENS_UP + Module2.BOX[2] / 2

    def framed(self, laid=None, petg=PETG, epoxy=EPOXY, glued=False):
        """The frame model of the bar as laid.  `glued`: with the computer on
        it and both its brackets glued on, to price the second of the two rules
        this file starts with."""
        laid = self.rods_laid if laid is None else laid
        nodes, members, masses, on = [], [], [], {c: {} for c in self.CHORDS}

        def node(x, yz):
            nodes.append(np.array([x, *yz]) * MM)
            return len(nodes) - 1

        def chord(c, x):
            k = round(float(x), 4)
            if k not in on[c]:
                on[c][k] = node(x, self.at[c])
            return on[c][k]

        rod = lambda d: Section.rod(d * MM)
        bar = lambda wide, deep: Section.rect(wide * MM, deep * MM)
        join = lambda i, j, section, m, tag: members.append(Member(i, j, section, m, tag=tag))
        blob, rungs = rod(self.d_chord), {}
        for r in laid:
            if r.kind == "chord":
                chord(*r.a), chord(*r.b)
                continue
            o = self.out(r.face) * (self.d_chord + r.d) / 2
            i, j = (node(x, self.at[c] + o) for c, x in (r.a, r.b))
            join(chord(*r.a), i, blob, epoxy, "glue"), join(chord(*r.b), j, blob, epoxy, "glue")
            if r.kind == "rung":
                rungs[r.a[1]] = i, j
            else:
                join(i, j, rod(r.d), material.CARBON_UD, r.kind)
        faces, xs, strip = {}, sorted(rungs), bar(self.board_strip, Module2.PCB_T)
        for name, pair in (("left", xs[:2]), ("right", xs[2:])):
            col = {}
            for x in pair:
                i, j = rungs[x]
                y = nodes[i][1] / MM
                z = [node(x, (y, h)) for h in self.hole_z]
                for p, q in zip([j, *z], [*z, i]):                    # bottom to top, as hole_z runs
                    join(p, q, rod(self.d_rung), material.CARBON_UD, "rung")
                for k, h in enumerate(self.hole_z):
                    p, q = node(x, (y + self.PLATE_BAR[1] / 2, h)), node(x, (y + self.board_y + Module2.PCB_T / 2, h))
                    join(z[k], p, blob, epoxy, "glue"), join(p, q, rod(Module2.HOLE_PAD), petg, "pillar")
                    col[x, k] = p, q
            u, v = pair
            for w, across, down, m, tag in ((0, bar(*self.PLATE_BAR), bar(self.rail_w, self.rail_y), petg, "plate"), (1, strip, strip, FR4, "board")):
                for k in (0, 1):
                    join(col[u, k][w], col[v, k][w], across, m, tag)
                for x in pair:
                    join(col[x, 0][w], col[x, 1][w], down, m, tag)
            cam = node(np.mean(pair), (nodes[col[u, 0][1]][1] / MM, 0.0))
            for _, q in col.values():
                join(q, cam, strip, FR4, "board")
            masses.append(PointMass.box(cam, (self.head_g + self.plate_g) * 1e-3, [v * MM for v in Module2.BOX]))
            faces[name] = [cam]
        middle = [chord(c, self.length / 2) for c in self.CHORDS]
        if glued:
            w, y, high = self.bracket_w, self.at["top"][0] + self.bracket_y, (PI_HOLES[2][1] - PI_HOLES[0][1]) / 2
            stands = {}
            for x in self.columns:
                up = []
                for c, side in (("top", 1), ("bottom", -1)):
                    foot, knee = node(x, (y + self.UPRIGHT / 2, side * self.side / 2)), node(x, (y + self.UPRIGHT / 2, side * high))
                    join(chord(c, x), foot, bar(w, self.foot_h), petg, "bracket"), join(foot, knee, bar(w, self.UPRIGHT), petg, "bracket")
                    stands[x, side] = node(x, (y + self.UPRIGHT + BOARD_BACK_MM + PI_T / 2, side * high))
                    join(knee, stands[x, side], bar(w, w), petg, "bracket")
                    up.append(knee)
                join(*up, bar(w, self.UPRIGHT), petg, "bracket")
            half = bar(PI_BOARD[1] / 2, PI_T)
            u, v = self.columns
            for side in (1, -1):
                join(stands[u, side], stands[v, side], half, FR4, "computer")
            for x in self.columns:
                join(stands[x, 1], stands[x, -1], half, FR4, "computer")
        for c in self.CHORDS:
            q = sorted(on[c].items())
            for (_, i), (_, j) in zip(q, q[1:]):
                join(i, j, blob, material.CARBON_UD, "chord")
        m = Model(nodes, members, masses, faces={**faces, "mount": middle}, name=self.label, depth=(1.5 * self.side / sqrt(3.0) + self.d_chord) * MM)
        m.fix(middle)
        return m

    @cached_property
    def model(self):
        return self.framed()

    @property
    def axes(self):
        return {"along the bar": np.array([1.0, 0, 0]), "fore and aft": np.array([0, 1.0, 0]), "up and down": np.array([0, 0, 1.0])}

    # a strip of the board as wide as from a hole to the board's middle line
    board_strip = Module2.HOLE_PITCH[1] / 2

    # --------------------------------------------------------- what it stands
    @staticmethod
    def end_forces(m, q, u):
        """(12,) N and Nm at the two ends of a member, in its own axes."""
        R, L = frame.local_axes(m.nodes[q.i], m.nodes[q.j])
        s = q.section
        K = frame.stiffness_local(q.material.E, q.material.G, s.A, s.Iy, s.Iz, s.J, L, q.pinned, s.shear)
        return K @ frame.transform(R) @ u[np.r_[m.dofs(q.i), m.dofs(q.j)]]

    def breaks_at(self, m=None):
        """{direction: (kg, what gives)} pressed on one camera, the bar held at
        its middle: the first rod to buckle between its joints, taken as hinged
        there, or to reach ROD_MPA in its skin."""
        m = self.model if m is None else m
        cam, out = m.faces["right"][0], {}
        carbon = [k for k, q in enumerate(m.members) if q.material is material.CARBON_UD]
        for name, axis in self.axes.items():
            f = np.zeros(m.n * m.DOF)
            f[cam * m.DOF:cam * m.DOF + 3] = 9.81 * axis
            u, worst = m.solve(f), (np.inf, "")
            for k in carbon:
                q = m.members[k]
                s, L, e = q.section, float(np.linalg.norm(m.nodes[q.j] - m.nodes[q.i])), self.end_forces(m, q, u)
                N, M = abs(e[6]), max(np.hypot(e[4], e[5]), np.hypot(e[10], e[11]))
                # pushed the other way the same rod is squeezed instead of pulled, so either sign counts
                worst = min(worst, (pi ** 2 * q.material.E * s.Iy / L ** 2 / max(N, 1e-9), "a %s rod buckles" % q.tag),
                            (ROD_MPA * 1e6 / max(N / s.A + M * sqrt(s.A / pi) / s.Iy, 1e-9), "a %s rod snaps" % q.tag))
            out[name] = worst
        return out

    @cached_property
    def push_kg(self):
        return {k: kg for k, (kg, _) in self.breaks_at().items()}

    @cached_property
    def tie_kg(self):
        """The most any one joint has to hold, as a weight hung from it, when
        a camera is pressed with PUSH_KG."""
        m, worst = self.model, 0.0
        cam = m.faces["right"][0]
        for axis in self.axes.values():
            f = np.zeros(m.n * m.DOF)
            f[cam * m.DOF:cam * m.DOF + 3] = PUSH_KG * 9.81 * axis
            u = m.solve(f)
            for q in m.members:
                if q.tag == "glue":
                    worst = max(worst, float(np.linalg.norm(self.end_forces(m, q, u)[6:9])))
        return worst / 9.81

    def finger_kg(self, kind="web"):
        """kg a fingertip may press on the middle of one rod, sideways, before
        it snaps: the longest of its kind between two joints."""
        if kind == "chord":
            xs = sorted({x for r in self.of_kind("web") for c, x in (r.a, r.b) if c == "back"})
            d, span = self.d_chord, max(np.diff(xs))
        else:
            r = max(self.of_kind(kind), key=lambda r: r.cut)
            d, span = r.d, r.cut * self.side / (self.side + 2 * self.past)
        return 4 * ROD_MPA * pi * d ** 3 / 32 / span / 9.81

    def warmth(self, m=None):
        """{cause: rad} by which the cameras turn against each other when the
        electronics have warmed up and the rest of the bar has not."""
        m = self.model if m is None else m
        at = [m.nodes[m.faces[k][0]] for k in ("left", "right")]
        (u, v), w, front = self.columns, self.bracket_w, self.at["top"][0]
        # a camera, its plate and the piece of rung between; the computer, its brackets and the rods between them
        cameras = lambda p: CAMERA_WARM_K if min(np.linalg.norm(p - c) for c in at) < Module2.HOLE_PITCH[0] * MM else 0.0
        computer = lambda p: COMPUTER_WARM_K if u - w < p[0] / MM < v + w and p[1] / MM > front - self.d_chord else 0.0
        turned = lambda hot: abs(metrics.relative_pose(m, m.solve(m.thermal_load(hot))).yaw)
        return {"warm cameras": turned(cameras), "warm computer": turned(computer)}

    def yaw(self, duty=HAND):
        return {**super().yaw(duty), **self.warmth()}

    # ------------------------------------------------------- what it is made of
    @property
    def rods(self):
        out = {}
        for r in self.rods_laid:
            out.setdefault(r.d, []).append(r.cut)
        return out

    def cut_list(self):
        """[(diameter, whole mm, how many, what for)], the longest first."""
        what = {"chord": "long rods", "web": "diagonals", "rung": "camera rungs", "tie": "end ties"}
        n = {}
        for r in self.rods_laid:
            k = (r.d, int(ceil(r.cut - 1e-6)))
            n.setdefault(k, []).append(what[r.kind])
        return [(d, mm, len(w), " and ".join(dict.fromkeys(w))) for (d, mm), w in sorted(n.items(), reverse=True)]

    def rods_to_buy(self, kerf=1.0):
        """{diameter: rods of the length sold}, each cut from the longest
        pieces down, a saw's width lost at every cut."""
        whole, out = parts.ROD_PACK_MM / 2, {}
        for d, mm, n, _ in self.cut_list():
            left = out.setdefault(d, [])
            for _ in range(n):
                k = next((k for k, v in enumerate(left) if v >= mm), None)
                if k is None:
                    left.append(whole)
                    k = len(left) - 1
                left[k] -= mm + kerf
        return {d: len(v) for d, v in out.items()}

    @cached_property
    def ties(self):
        """[(chord, from, to, [rods])], mm: each joint and the length of chord
        its thread takes.  Two rods that end at the same mark are tied as one."""
        at = {}
        for r in self.of_kind("web", "rung", "tie"):
            for c, x in (r.a, r.b):
                mark = self.stations[np.abs(self.stations - x).argmin()]
                at.setdefault((c, r.face, mark if r.kind != "rung" and abs(x - mark) < self.beside + 0.01 else x), []).append((x, r))
        return sorted(((c, min(x for x, _ in q) - LASH_MM / 2, max(x for x, _ in q) + LASH_MM / 2, [r for _, r in q]) for (c, _, _), q in at.items()), key=lambda t: t[:2])

    def mass(self, computer=False):
        carbon = sum(Stock.rho_lin(d) * sum(v) / 1000.0 for d, v in self.rods.items())
        out = {"carbon rods": carbon, "joints, thread and epoxy": self.truss.joint_mass * len(self.ties),
               "two camera plates": 2 * self.plate_g, "two cameras": 2 * self.camera.mass_g, "two cables": 2 * parts.CABLE_G,
               "two brackets for the computer": 2 * self.bracket.volume * PETG_G_MM3}
        if computer:
            out["Raspberry Pi 5"] = parts.PI5_G
        return out

    # ============================================================ THE COMPUTER
    @cached_property
    def columns(self):
        """x of the Pi's two brackets, each behind a column of its holes.  The
        left one is as near the middle joint as its feet go, which brings the
        camera sockets to the middle of the bar."""
        g, a, half = self.beside, self.lean(self.pitch - 2 * self.beside), self.foot_h / 2
        past_the_tie = g + LASH_MM / 2 + LUMP_MM
        past_the_rod = g + half / tan(a) + (self.d_diag / 2 + LUMP_MM) / sin(a)
        left = self.length / 2 - self.bracket_w / 2 - max(past_the_tie, past_the_rod)
        return left, left + PI_HOLES[1][0] - PI_HOLES[0][0]

    def on_pi(self, across, up, out=0.0):
        """(x, y, z) of a place on the Pi, given as its drawing does: mm from
        its lower left corner, and out from the side its parts are on.  That
        side looks forward and its power goes in from below, so its drawing
        runs from right to left along the bar."""
        return np.array([self.columns[1] + PI_HOLES[0][0] - across,
                         self.at["top"][0] + self.bracket_y + self.UPRIGHT + BOARD_BACK_MM + PI_T + out, up - PI_BOARD[1] / 2])

    def ribbon(self, side):
        """(n, 3) mm: the way a camera's cable runs, end to end.  Out of the
        nearer of the Pi's two sockets, over whatever stands on the Pi beside
        it, along the front of the bar below the camera plates, and folded up
        into the camera."""
        way, far = (1, 0.0) if side == "right" else (-1, PI_BOARD[0] + 3.0)
        socket = PI_SOCKETS[0] - way * PI_SOCKET_APART / 2
        # to the left stands the network socket, as tall as anything on the board; to the right nothing is taller than the camera sockets
        near, over = (socket - 3.0, PI_SOCKET_UP + 2.0) if side == "right" else (PI_BOARD[0] - 21.0, PI_TALLEST + 2.0)
        (x0, y0, z0), x1, z1 = self.on_pi(socket, PI_SOCKETS[1]), self.lenses[side], self.board_z[0]
        y1 = self.at["top"][0] + (self.d_chord + self.d_rung) / 2 + self.board_y - CAMERA_SOCKET[2] / 2
        return np.array([(x0, y0 + 1.0, z0), (x0 + 3 * way, y0 + PI_SOCKET_UP + 2.0, z0), self.on_pi(near, PI_SOCKETS[1], over),
                         self.on_pi(far, PI_SOCKETS[1], over), (x1, y1, z0), (x1, y1, z1 + 4.0)])

    def slack(self, side):
        """mm of cable left over"""
        return parts.CABLE_MM - float(np.linalg.norm(np.diff(self.ribbon(side), axis=0), axis=1).sum())

    def arrives(self, side):
        """Which way the contacts face where a cable reaches its camera, if it
        has them on one side of it at both ends: 1 is towards the board, where
        they belong, and -1 is away from it.  At the Pi they face the network
        socket."""
        return int(np.sign(carried(self.ribbon(side), *self.LEAVES)[Y]))

    def half_twist(self, side):
        """mm of its length a cable loses to half a twist on its straight way
        along the bar: its edges go round while its middle goes straight."""
        run = float(np.linalg.norm(np.diff(self.ribbon(side), axis=0)[3])) - 2 * RIBBON_W
        return run - sqrt(run ** 2 - (pi * RIBBON_W / 2) ** 2)

    # ================================================================ PRINTED
    PLATE_BAR = (5.0, 2.0)         # height and depth of the two bars that join the plate's rails
    UPRIGHT = 4.0                  # depth of a bracket's upright

    @property
    def rail_w(self):
        return self.d_rung + FIT_MM + 2 * WALL_MM

    @property
    def rail_y(self):
        """From the rung's axis to the front of the rail on it."""
        return self.d_rung / 2 + 2.0

    @property
    def board_y(self):
        """From the rung's axis to the back of the camera's board."""
        return self.rail_y + BOARD_BACK_MM

    @cached_property
    def plate(self):
        """What a camera stands on.  From the lens: x along the bar, y forward
        from the rungs' axes, z up.  Two rails lie on the rungs, half a rung let
        into the back of each, with room on each between its two pillars to tie
        it on; the pillars stand behind the board's holes."""
        h, zs, pad = Module2.HOLE_PITCH[0] / 2, self.hole_z, Module2.HOLE_PAD / 2
        end = pad + LASH_MM / 2
        rails = [Prism(Y, 0, self.rail_y, box(zs[0] - end, zs[1] + end, x - self.rail_w / 2, x + self.rail_w / 2)) for x in (-h, h)]
        bars = [Prism(Y, 0, self.PLATE_BAR[1], box(z - self.PLATE_BAR[0] / 2, z + self.PLATE_BAR[0] / 2, -h, h)) for z in zs]
        pillars = [Prism(Y, 0, self.board_y, disc(z, x, 2 * pad)) for x in (-h, h) for z in zs]
        grooves = [Prism(Z, zs[0] - 2 * end, zs[1] + 2 * end, disc(x, 0, self.d_rung + FIT_MM)) for x in (-h, h)]
        screws = [Prism(Y, self.board_y + Module2.PCB_T - SCREW_MM - 1.0, self.board_y + 1.0, disc(z, x, PILOT_D)) for x in (-h, h) for z in zs]
        return Part("camera plate", (*rails, *bars, *pillars), (*grooves, *screws), up=Y)

    @cached_property
    def plate_g(self):
        return self.plate.volume * PETG_G_MM3

    @property
    def bracket_w(self):
        return TIE[0] + 2 * WALL_MM

    @property
    def bracket_y(self):
        """From the front chords' axes to the back of a bracket's upright, which
        passes in front of the diagonals and their joints."""
        return self.d_chord / 2 + self.d_diag + LUMP_MM

    @property
    def foot_h(self):
        return self.d_chord + FIT_MM + 2 * WALL_MM

    @cached_property
    def bracket(self):
        """One of the two uprights the Pi is screwed to.  x along the bar from
        the column of holes, y forward from the front chords' axes, z up.  One
        outline pushed through: a foot on each chord, with a passage for a cable
        tie between the chord and the upright, and a stud behind each hole."""
        w, y, f, top = self.bracket_w / 2, self.bracket_y, self.foot_h / 2, self.side / 2
        high, front = (PI_HOLES[2][1] - PI_HOLES[0][1]) / 2, self.bracket_y + self.UPRIGHT
        solid = [Prism(X, -w, w, box(y, front, -top - f, top + f))]
        solid += [Prism(X, -w, w, box(0, front, z - f, z + f)) for z in (-top, top)]
        solid += [Prism(Y, y, front + BOARD_BACK_MM, octagon(z, 0, 2 * w)) for z in (-high, high)]
        holes = [Prism(X, -2 * w, 2 * w, disc(0, z, self.d_chord + FIT_MM)) for z in (-top, top)]
        holes += [Prism(Z, z - 2 * f, z + 2 * f, box(-TIE[0] / 2, TIE[0] / 2, y - TIE[1], y)) for z in (-top, top)]
        tip = front + BOARD_BACK_MM + PI_T - SCREW_MM - 1.0
        holes += [Prism(Y, tip, front + BOARD_BACK_MM + 1.0, disc(z, 0, PILOT_D)) for z in (-high, high)]
        return Part("computer bracket", tuple(solid), tuple(holes), up=X)

    # ---------------------------------------------------------- and the stands
    def stand_at(self):
        """x of the stands that hold the long rods while the glue sets: in the
        middle of a bay, where no rod of any face is near a chord, one in the
        first bay and one in the last, and as many as keep a rod pressed by
        FINGER_KG between them from giving way by a diagonal's thickness."""
        EI = Stock.E * Stock.I_rod(self.d_chord)
        mid = (self.stations[1:] + self.stations[:-1]) / 2
        for n in range(2, self.bays + 1):
            k = np.unique(np.round(np.linspace(0, self.bays - 1, n)).astype(int))
            if FINGER_KG * 9.81 * max(np.diff(mid[k])) ** 3 / (48 * EI) < self.d_diag:
                return mid[k]
        return mid

    STAND_WALL, STAND_THICK = 8.0, 10.0

    @property
    def stand_low(self):
        """The lowest chord's axis above the table: its tips and ties clear it."""
        return self.STAND_WALL + LUMP_MM + self.d_chord / 2 + self.d_diag + self.past

    def in_stand(self, P, up="front", lift=0.0):
        """Points (n, 3) of the bar as they lie in the stands with one face up:
        x along the bar, then across, then above the table."""
        v = self.out(up)                                     # (y, z) of up; across is v turned back by a right angle
        P = np.asarray(P, float).reshape(-1, 3)
        base = self.stand_low + self.side / sqrt(3.0)
        return np.stack([P[:, 0], P[:, 1:] @ np.array([v[1], -v[0]]), P[:, 1:] @ v + base + lift], 1)

    @cached_property
    def stand(self):
        """x along the bar from its middle, y across, z up from the table.  It
        touches the three chords and nothing else, whichever face is up, and the
        bar lifts straight out.  Stood on its side it holds the finished bar
        with the cameras looking level."""
        t, wall, low = self.STAND_THICK / 2, self.STAND_WALL, self.stand_low
        high, r = low + self.side * sqrt(3.0) / 2, (self.d_chord + 1.5 * FIT_MM) / 2
        deep = self.d_chord / 4                               # the slot's lip above the rod's axis: it cannot roll out, and stands proud to be tied
        inner = self.side / 2 + (self.bracket_y + 0.5) / cos(pi / 6)      # clear of what stands out of the two faces below
        half, hold = inner + wall, r + 2 * WALL_MM
        solid = [box(-half, half, 0, wall), box(-hold, hold, 0, low + deep)]
        solid += [box(*sorted((s * inner, s * half)), 0, high + deep) for s in (-1, 1)]
        solid += [box(*sorted((s * (self.side / 2 - hold), s * half)), high - r - wall / 2, high + deep) for s in (-1, 1)]
        brace = 2 * wall
        solid += [np.array([(s * half, wall), (s * (inner - brace), wall), (s * inner, wall + brace), (s * half, wall + brace)][::s]) for s in (-1, 1)]
        slots = [slot(y, z, 2 * r, z + 2 * wall) for y, z in ((0, low), (-self.side / 2, high), (self.side / 2, high))]
        screws = [Prism(Z, -1, wall + 1, disc(0, s * self.side / 4, 4.0)) for s in (-1, 1)]
        return Part("stand", tuple(Prism(X, -t, t, q) for q in solid), (*(Prism(X, -2 * t, 2 * t, q) for q in slots), *screws), up=X)


@lru_cache(maxsize=1)
def first():
    """The bar to build first, out of the rods on the shelf."""
    return FirstBar.of(IN_STOCK)
