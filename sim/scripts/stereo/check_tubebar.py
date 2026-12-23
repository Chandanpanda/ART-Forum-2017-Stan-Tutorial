"""The easy bar, two carbon tubes in three printed blocks: does it hold still,
does it hold, and does it go together.

    python3 sim/scripts/stereo/check_tubebar.py [-v]

   1  nothing bigger does better for its weight, and it is what the README says
   2  it turns the eyes by what beams' own formulas say, and by less than the
      walk leaves anyway, whatever the plastic and the tubes turn out to be.
      Must fail: cameras beside the back tube; and one tube alone, however
      thick
   3  it takes the push it is asked to, by the formulas for a wall that bends
      and a box that is twisted.  Must fail: a flat floor over the tripod where
      there is a beam
   4  the cables reach, one of them with half a twist.  Must fail: cameras a
      centimetre further out
   5  the blocks fit the tubes, the cameras, the Pi and a tripod's nut, stand in
      no camera's view, and print without supports
   6  it stands on a table by itself, looking level, and does not rock on a
      tripod
   7  the 3D design that tubebar_cad.py writes is this bar: its blocks are as
      large as the page on claude.ai found them, and every part has one place
"""
import sys
from dataclasses import replace

from common import Report, np
from firstbar_cad import bodies
from solid import block, flat_cable, pictured, screwed, stuff
from stereo import bars, budget, firstbar as fb, parts, tubebar as tb
from stereo.chosen import CHOSEN
from stereo.design import PUSH_KG
from truss.spec import Module2, Payload
from tubebar_cad import TubePage

check = Report("check_tubebar")
README = 171, 6043, 2.04, 1.09       # g, rupees, m at 100 m with a soft lens and with a sharp one, as sim/stereo/README.md has them
DRAWN_MM3 = 10041, 28719             # a camera block and the middle one, as the 3D design's own program measured them.  Change them only with the design
BRIDGE_MM = 3.0                      # printed across thin air without sagging, held at both ends


def price(bar):
    """m g: its error at 100 m times all there is to carry"""
    return float(bar.error(100.0)) * sum(bar.mass(computer=True).values())


def by_formula(bar):
    """rad: (its weight, the sun on one side), by the formulas of beams.

    A camera's block turns with the ends of the tubes, which its web holds
    back.  The web is a short deep beam turned the same way at both its ends:
    it bends, which turns its middle back, and shears, which takes it along;
    and its ends are the inner edges of two thick grips, which move the other
    way as those turn."""
    t, L, s = bar.tube, bar.reach / 1e3, bar.apart / 1e3
    (A, I), E, l = t.section, t.stuff.E, 2 * (bar.apart / 2 - bar.ring) / 1e3
    past = 2 * t.stuff.rho * A * (bar.length / 2 - bar.reach) / 1e3
    F, w = 9.81 * ((bar.camera.mass_g + Payload.HEAD_EXTRA + bar.block_g + 2 * tb.GLUE_G) * 1e-3 + past), 9.81 * t.stuff.rho * A
    web = tb.Beam.of(bar.block, bar.web)
    bends, shears = l / (6 * fb.PETG.E * web.Iz), 2 / (l * fb.PETG.G * web.shear[0])
    free = F * L ** 2 / (4 * E * I) + w * L ** 3 / (6 * E * I)
    M = s / l * free / (bends + shears + (s / l) ** 2 * L / (E * I) + 4 * L / (l ** 2 * E * A))
    end = free - s / l * M * L / (E * I)
    middle = -(s - l) / l * end + 4 * M * L / (l ** 2 * E * A) + M * (shears - bends / 2)
    return 2 * abs(middle), abs(t.stuff.alpha) * t.lit_K * bar.baseline / s


def moved_px(bar, m):
    """px at long range by which bar `m` moves the cameras, all causes."""
    f = bar.camera.f_px * bar.camera.sharp_W / bar.camera.W
    every = {**budget.bar_yaw(m, replace(budget.HAND, tip_mass_g=0.0)), **bar.warmth(m)}
    return f * float(np.sqrt(sum(v ** 2 for v in every.values())))


def main():
    bar = tb.TubeBar.of()
    f = bar.camera.f_px * bar.camera.sharp_W / bar.camera.W
    floor = budget.CALIBRATION_FLOOR_PX

    # ------------------------------------------------------------------ 1
    more = (5, 0, 0), (20, 0, 0), (0, 4, 0), (0, 14, 0), (0, 0, 0.4), (0, 0, 1.6), (5, 4, 0.4), (20, 14, 1.6)
    others = [replace(bar, apart=bar.apart + a, block=bar.block + b, web=bar.web + w) for a, b, w in more]
    best = min(others, key=price)
    check("nothing bigger does better for its weight (1)", price(bar) <= price(best), "%s: %.0f m g; next %s: %.0f" % (bar.label, price(bar), best.label, price(best)))
    is_ = sum(bar.mass().values()), sum(bar.cost().values()), float(bar.error(100.0)), float(bar.error(100.0, sharp=True))
    check("it is what the README says (1)", all(abs(a - b) < e for a, b, e in zip(is_, README, (0.6, 1, 0.006, 0.006))), "%.1f g, %.0f rupees, %.3f and %.3f m" % is_)

    # ------------------------------------------------------------------ 2
    yaw, by_hand = bar.yaw(), by_formula(bar)
    for name, want in zip(("its own weight", "sun on one side"), by_hand):
        check("%s turns the eyes by what beams' formulas say, to a hundredth of a pixel (2)" % name, abs(yaw[name] - want) * f < 0.01,
              "%.1f urad, %.1f by the formula" % (yaw[name] * 1e6, want * 1e6))
    px = moved_px(bar, bar.model)
    check("all of it together is less than half of what the walk leaves (2)", px < floor / 2, "%.3f px of %.2f: %s" % (px, floor, ", ".join("%s %.3f" % (k, v * f) for k, v in yaw.items())))
    soft = lambda q, k: replace(q, E=q.E * k, G=q.G * k)
    got = {name: moved_px(bar, bar.framed(**what)) for name, what in (
        ("plastic half as stiff", dict(petg=soft(fb.PETG, 0.5))), ("twice as stiff", dict(petg=soft(fb.PETG, 2.0))), ("growing half as much again", dict(petg=replace(fb.PETG, alpha=90e-6))),
        ("tubes a quarter softer", dict(tube=soft(bars.DRAWN, 0.75))), ("growing twice as much", dict(tube=replace(bars.DRAWN, alpha=2 * bars.DRAWN.alpha))), ("and the other way", dict(tube=replace(bars.DRAWN, alpha=-2 * bars.DRAWN.alpha))))}
    check("and less than all it leaves whatever the plastic and the tubes turn out to be (2)", max(got.values()) < floor, ", ".join("%s %.3f" % q for q in got.items()))
    back = replace(bar, beside=-(bar.apart / 2 - bar.ring - tb.PLATE_MM / 2)).warmth()
    check("must fail: cameras beside the back tube, warmed by nothing but themselves (2)", back["warm cameras"] * f > floor, "%.2f px" % (back["warm cameras"] * f))
    # with nothing round it but the first camera's own two mounts, and all its fibres along it whatever the shop says
    single = lambda t: float(t.reading(CHOSEN).error(100.0)) * (t.grams(CHOSEN) + parts.PI5_G)
    alone = min((bars.tube(s) for s in (*parts.WOUND_INR, *parts.DRAWN_INR)), key=single)
    check("must fail: one tube alone for its weight, the best of those on sale (2)", single(alone) > 1.1 * price(bar),
          "%s: %.0f m g, %.2f m at 100 m, %.0f g" % (alone.name, single(alone), alone.reading(CHOSEN).error(100.0), alone.grams(CHOSEN)))

    # ------------------------------------------------------------------ 3
    push = bar.breaks_at()
    check("it takes %.0f kg on one camera from any side (3)" % PUSH_KG, min(bar.push_kg.values()) >= PUSH_KG, "; ".join("%s %.1f kg, then %s" % (k, *v) for k, v in push.items()))
    kg = tb.PRINT_MPA / 9.81
    wall = kg * bar.block * tb.PLATE_MM ** 2 / 6 / bar.lens_z
    check("fore and aft it is what bends its wall, to a tenth (3)", abs(push["fore and aft"][0] / wall - 1) < 0.1, "%.2f kg, %.2f by the formula" % (push["fore and aft"][0], wall))
    (_, _), (a, b) = bar.spans
    ring = (b - a - tb.WALL_MM) * (2 * bar.ring - tb.WALL_MM)                                  # mm2 inside the middle of the beam's walls
    twist = lambda W: kg / np.sqrt(3) * W / (bar.reach / 2)                                    # each half of the beam holds one tube
    beam, flat = twist(2 * ring * tb.WALL_MM), twist((b - a) * tb.PLATE_MM ** 2 / 3)
    said = min(v[0] for v in [(1e6 / max(1e-9, np.sqrt(3) * abs(fb.FirstBar.end_forces(bar.model, q, pushed(bar))[3]) / q.section.twist / tb.PRINT_MPA),) for q in bar.model.members if q.tag == "beam"])
    check("up and down twists the beam over the tripod as Bredt's formula has it, to a tenth (3)", abs(said / beam - 1) < 0.1 and beam > PUSH_KG, "%.1f kg, %.1f by the formula" % (said, beam))
    check("must fail: a flat floor there, as thick as the rest (3)", flat < PUSH_KG / 2, "%.1f kg" % flat)
    check("a tube takes ten times the finger that snaps a rod of the first truss bar (3)", bar.finger_kg > 10 * fb.first().finger_kg(), "%.0f kg, %.1f" % (bar.finger_kg, fb.first().finger_kg()))

    # ------------------------------------------------------------------ 4
    slack = {s: bar.slack(s) for s in bar.lenses}
    check("the cables reach with slack to spare (4)", min(slack.values()) >= fb.RIBBON_SPARE_MM, ", ".join("%s %.0f mm over" % q for q in slack.items()))
    check("must fail: a centimetre further out (4)", min(bar.slack(s, bar.reach + 10.0) for s in bar.lenses) < fb.RIBBON_SPARE_MM)
    check("just one of them arrives at its camera the wrong way round, and its length is counted with half a twist (4)", sorted(bar.arrives(s) for s in bar.lenses) == [-1, 1],
          ", ".join("%s %+d" % (s, bar.arrives(s)) for s in bar.lenses))

    # ------------------------------------------------------------------ 5
    middle = np.array([bar.length / 2, 0.0, 0.0])
    placed = [(bar.camera_block, np.array([x, 0.0, 0.0])) for x in bar.lenses.values()] + [(bar.middle_block, middle)]
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    skin = np.stack([0 * a, np.cos(a) * bar.size[0] / 2, np.sin(a) * bar.size[0] / 2], 1)
    tube = np.concatenate([skin + [x, k * bar.apart / 2, 0] for x in np.arange(0, bar.length + 1, 2.0) for k in (-1, 1)])
    room = [part.distance(tube - at) for part, at in placed]
    check("both tubes slide through every ring with room for glue, and through nothing else (5)", all(0.1 < d.min() < 0.2 for d in room), ", ".join("%.2f mm" % d.min() for d in room))
    rows = [(x, bar.board_y - 2.0, bar.lens_z + z) for x in (-Module2.HOLE_PITCH[0] / 2, Module2.HOLE_PITCH[0] / 2) for z in bar.hole_z]
    found = screwed(bar.camera_block, rows, fb.Y) + screwed(bar.middle_block, [bar.on_pi(*h, -fb.PI_T - 2.0) - middle for h in fb.PI_HOLES], fb.Z)
    check("every hole of the camera's board and of the Pi has a screw hole behind it (5)", len(found) == 8 and all(found), "%d of %d" % (sum(found), len(found)))
    wide, up, deep = fb.CAMERA_SOCKET
    low = bar.lens_z + bar.board_z[0]
    socket = block((-wide / 2, bar.board_y - deep, low), (wide / 2, bar.board_y, low + up))
    room = float(bar.camera_block.distance(socket).min())
    check("the block leaves the camera's cable socket free (5)", room > 0.5, "%.1f mm" % room)
    lo, holes = bar.on_pi(0, 0), [bar.on_pi(*q) for q in fb.PI_HOLES]
    pi = block(lo - [0, 0, fb.PI_T + fb.PI_UNDER], lo + [*fb.PI_BOARD, fb.PI_TALLEST], 2.0)
    under = pi[pi[:, 2] < lo[2] - fb.PI_T]
    bare = np.min([np.hypot(under[:, 0] - h[0], under[:, 1] - h[1]) for h in holes], 0) > fb.PI_PAD / 2 + 0.75
    from_tube = lambda P: float(np.min([np.hypot(P[:, 1] - k * bar.apart / 2, P[:, 2]) for k in (-1, 1)])) - bar.size[0] / 2
    room = min(float(bar.middle_block.distance(under[bare] - middle).min()), from_tube(pi))
    check("the Pi and what it has underneath touch nothing but the posts (5)", room > 0.3, "%.1f mm" % room)
    # a USB-C plug in the Pi's power socket, which looks backwards 1.6 above its board: 12 x 7 with its cable
    plug = block(bar.on_pi(11.2 - 6, -35, 1.6 - 3.5), bar.on_pi(11.2 + 6, -1, 1.6 + 3.5))
    room = min(float(bar.middle_block.distance(plug - middle).min()), from_tube(plug))
    check("and a straight power plug goes in over the back tube (5)", room > 1.0, "%.1f mm" % room)
    cables = {k: flat_cable(bar, k) for k in bar.lenses}
    room = min([from_tube(q) for q in cables.values()] + [float(part.distance(q - at).min()) for q in cables.values() for part, at in placed])
    check("the cables run clear of the tubes and the printed parts (5)", room > 0.4, "%.1f mm" % room)
    q = bar.middle_block.holes[2].outline
    t = np.arange(6) * np.pi / 3
    nut = np.stack([np.cos(t), np.sin(t)], 1) * tb.NUT[0] / 2                                  # its flats' middles, two of them along the bar
    top = bar.middle_block.holes[2].lo + tb.NUT[1]
    loose = float(bar.middle_block.distance(np.column_stack([nut, np.full(6, top - 1.0)])).min())
    free = bar.pi_z - fb.PI_UNDER + bar.ring
    check("a tripod's nut drops into its pocket and does not turn there, and the screw has room (5)", 0.1 < loose < 0.3 and len(q) == 6 and top < bar.ring and free > tb.PLATE_MM + tb.NUT[1] + 3,
          "%.2f mm round it, %.0f mm from the tripod to the Pi" % (loose, free))
    everything = np.concatenate([tube, pi, plug, *cables.values()] + [stuff(part, at) for part, at in placed])
    inside = [pictured(everything, at + [0, bar.board_y + Module2.PCB_T, bar.lens_z]) for _, at in placed[:2]]
    check("nothing of it is in a camera's picture (5)", sum(inside) == 0, "%d of %d points" % (sum(inside), len(everything)))
    for q in (bar.camera_block, bar.middle_block):
        check("the %s prints without supports (5)" % q.name, q.overhang() <= BRIDGE_MM / 2, "%.1f mm at most past what holds it" % q.overhang())

    # ------------------------------------------------------------------ 6
    feet = [part.extent[0, 2] for part, _ in placed]
    lumps = [(bar.mass()["two carbon tubes"], np.array([bar.length / 2, 0, 0])), (parts.PI5_G, bar.on_pi(*np.array(fb.PI_BOARD) / 2))]
    lumps += [(bar.block_g + bar.camera.mass_g, at + [0, 0, bar.lens_z]) for _, at in placed[:2]] + [(bar.middle_g, middle)]
    g = np.array([m for m, _ in lumps])
    off = float(g @ np.array([p[1] for _, p in lumps]) / g.sum())
    check("it stands on a table by itself: all three blocks have their feet at one height and its weight is over them (6)", np.ptp(feet) < 1e-9 and abs(off) < bar.apart / 4,
          "%.1f mm from halfway between tubes %.0f mm apart" % (off, bar.apart))
    (_, _), (a, b) = bar.spans
    check("the tripod's screw is in the middle of a flat place as long as what a tripod's screw holds down (6)", abs(a + b) < 1e-9 and holds_down(b) > PUSH_KG, "%.0f mm along the bar; %.1f kg" % (b - a, holds_down(b)))

    # ------------------------------------------------------------------ 7
    size = [part.plastic(1) for part in (bar.camera_block, bar.middle_block)]
    check("the blocks in the 3D design are these, to 2% of their plastic (7)", all(abs(a / b - 1) < 0.02 for a, b in zip(size, DRAWN_MM3)), ", ".join("%.0f mm3 and %.0f" % q for q in zip(size, DRAWN_MM3)))
    used, places, many = bodies(TubePage(bar).all())
    check("and every part of it has one place (7)", used == places and many["tube.part"] == 2 and many["screw.part"] == 12, "%d parts" % len(used))
    return check.done()


def pushed(bar):
    """N and Nm in the frame model for 1 kg up on the right camera"""
    m = bar.model
    q = np.zeros(m.n * m.DOF)
    q[m.faces["right"][0] * m.DOF + 2] = 9.81
    return m.solve(q)


def holds_down(half):
    """kg up on one camera at which the bar tips on a tripod whose screw, done
    up by hand, pulls it on to its plate with some 900 N [VERIFY]: 1.2 Nm on a
    1/4 inch thread, of which a fifth of its width is lever.  `half`: mm from
    the screw to the edge it tips over."""
    return 1.2 / (0.2 * 6.35e-3) * half / tb.TubeBar.of().reach / 9.81


if __name__ == "__main__":
    sys.exit(main())
