"""The two-tube bar as a 3D design: every part, and where each one goes.

    python3 sim/scripts/stereo/tubebar_cad.py FOLDER

Writes the files of a "3D Builds" page on claude.ai, as firstbar_cad.py does
for the first truss bar, whose camera, computer and screws these are too.  No
size is typed here that stereo/tubebar.py works out.

The design's axes: X from the camera's left to its right as one stands before
it, Y away from the one who looks, Z up from the table the bar stands on with
the feet of its three blocks.  The bar's own x runs the other way and its y
towards the viewer.
"""
import sys

from firstbar_cad import CABLE_W, PRINT, Page, n, np, pt, save
from firstbar_guide import try_it
from stereo import firstbar as fb, parts, tubebar as tb
from truss.spec import Module2
from tubebar_guide import build_it

GRIP = """let bore = tube_d + %s
  let grip = bore / 2 + %s
  // Eight sides: a flat one to stand on, and nothing that needs supports.
  let eight = formula(is: polygon(ring(center: [0, 0], d: 2 * grip / cos(22.5 deg), count: 8, start: 22.5 deg)))""" % (n(tb.BORE_MM), n(tb.WALL_MM))
PLA = 'warning "PLA goes soft in a car in the sun%s."'
STRIP = 0.3                                                              # mm, how thick a cable is


class TubePage(Page):
    """The bar's places in the design's axes, and the files written so far."""
    TABS = build_it, try_it

    def __init__(self, bar):
        self.bar, self.files = bar, {}
        self.high = bar.ring                                             # the tubes' axes above the table

    def glass(self, side):
        b = self.bar
        return self.at((b.lenses[side], b.board_y + 8, b.lens_z))

    # -------------------------------------------------------------- the parts
    def tube(self):
        (D, d), stuff = self.bar.size, self.bar.tube.stuff
        self.write("tube.part", """
part "Carbon tube" {
  material "Pultruded carbon tube" (density: %s kg/m3, modulus: %s GPa, ultimate: %s MPa)
  color "#2a2c31"
  bought
  designation "Pultruded carbon fibre tube, %s mm outside, %s mm inside, 1 m long"

  param d: length = %s "Outside"
  param inside: length = %s "Inside"
  param length: length = %s "Length"

  // Used as it comes, nothing is cut.
  sketch section on yz { outline = circle(d: d) - circle(d: inside) }
  tube = extrude(section, length, both: true)
  frame middle = place(origin: [0, 0, 0], z: [1, 0, 0], x: [0, 1, 0])
}""" % (n(stuff.rho), n(stuff.E / 1e9), n(tb.TUBE_MPA), n(D), n(d), n(D), n(d), n(self.bar.length)))

    def camera_block(self):
        """x the way the camera looks, y up from the tubes' axes, z along the
        bar."""
        b = self.bar
        low, high = (b.lens_z + z for z in b.hole_z)
        self.write("camera_block.part", """
part "Camera block" {
  material "PETG"
  color "%s"
  made by print(walls: 4, infill: 100)
  or made by print(walls: 4, infill: 100), material "PLA", %s

  param tube_d: length = %s "Tube's outside"
  param apart: length = %s "Tubes, middle to middle"
  param along: length = %s "Length along the tubes"
  param web: length = %s "Flat part between the tubes"
  param wall: length = %s "Wall behind the camera"
  param lens_up: length = %s "Lens above the tubes' middle"
  param hole_step: length = %s "Camera's holes, side to side"
  param hole_rise: length = %s "Camera's holes, up and down"
  param pad: length = %s "Pillars"
  param stand_off: length = %s "Room behind the camera's board"
  %s
  let low_hole = lens_up - %s
  let top = low_hole + hole_rise + pad / 2
  let front = wall / 2 + stand_off

  // why: the wall stands just halfway between the tubes.  Warm plastic pushes them apart, and anywhere else that turns the camera.
  sketch side_view on xy {
    back_tube = move(eight(), by: [-apart / 2, 0])
    front_tube = move(eight(), by: [apart / 2, 0])
    between = rect(apart, web)
    upright = rect(wall, top, center: [0, top / 2])
    outline = back_tube + front_tube + between + upright
  }
  body = extrude(side_view, along, both: true)
  // A pillar behind each of the camera's holes.  It leans on the wall at 45 degrees, so that it prints standing on end.
  let pillar = formula(s, is: polygon([[0, s - pad / 2 - front], [0, s + pad / 2], [front, s + pad / 2], [front, s - pad / 2]]))
  sketch low_plan on xz(-low_hole - pad / 2) { two = pillar(-hole_step / 2) + pillar(hole_step / 2) }
  low_pillars = extrude(low_plan, pad)
  sketch high_plan on xz(-low_hole - hole_rise - pad / 2) { two = pillar(-hole_step / 2) + pillar(hole_step / 2) }
  high_pillars = extrude(high_plan, pad)
  flat_end = cut(below: xy(-along / 2))
  // The tubes slide through, with room for glue.
  sketch bore_plan on xy { bores = circle(d: bore, center: [-apart / 2, 0]) + circle(d: bore, center: [apart / 2, 0]) }
  bores = cut(bore_plan)
  // An M2 screw cuts its own thread in these.
  sketch screw_plan on yz(front) { ways = repeat(circle(d: %s), at: grid(center: [low_hole + hole_rise / 2, 0], count: [2, 2], step: [hole_rise, hole_step])) }
  screw_holes = cut(screw_plan, depth: %s)

  frame on_tubes = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])
  frame seat = place(origin: [front, lens_up, 0], z: [1, 0, 0], x: [0, 0, -1])
  frame print_bed = place(body.start, at: [0, 0])
}""" % (PRINT, PLA % "", n(b.size[0]), n(b.apart), n(b.block), n(b.web), n(tb.PLATE_MM), n(b.lens_z), n(Module2.HOLE_PITCH[0]), n(high - low), n(Module2.HOLE_PAD), n(fb.BOARD_BACK_MM),
        GRIP, n(b.lens_z - low), n(fb.PILOT_D), n(fb.SCREW_MM - Module2.PCB_T + 1.0)))

    def middle_block(self):
        """x along the bar, y the way the cameras look, z up from the
        table."""
        b = self.bar
        (fa, fb_), (_, near) = b.spans
        side = (fb.PI_HOLES[2][1] - fb.PI_HOLES[0][1])
        self.write("middle_block.part", """
part "Middle block" {
  material "PETG"
  color "%s"
  made by print(walls: 4, infill: %d)
  or made by print(walls: 4, infill: %d), material "PLA", %s

  param tube_d: length = %s "Tube's outside"
  param apart: length = %s "Tubes, middle to middle"
  param holes_along: length = %s "Computer's holes, the long way"
  param holes_across: length = %s "Computer's holes, the short way"
  param near_hole: length = %s "From the tripod's screw to the nearer holes"
  param post: length = %s "Posts under the computer"
  param post_h: length = %s "Posts, up from the table"
  param floor_h: length = %s "Floor"
  param nut_w: length = %s "Tripod nut, across its flats"
  %s
  let far_hole = near_hole - holes_along
  let beam = 2 * near_hole + post
  let strip = %s

  // why: a hollow beam and not a flat floor.  Lifting one camera twists this block, and a flat floor would snap.
  sketch beam_plan on xy { across = rect(beam, apart) }
  cross_beam = extrude(beam_plan, 2 * grip)
  sketch floor_plan on xy {
    far_strip = rect(post, apart, center: [far_hole, 0])
    side_strip = rect(holes_along + post, strip, center: [(near_hole + far_hole) / 2, (apart - strip) / 2])
    strips = far_strip + side_strip + mirror(side_strip, across: x)
  }
  strips = extrude(floor_plan, floor_h)
  sketch near_rings_plan on yz(-beam / 2) { rings = move(eight(), by: [-apart / 2, grip]) + move(eight(), by: [apart / 2, grip]) }
  near_rings = extrude(near_rings_plan, beam)
  sketch far_rings_plan on yz(far_hole - post / 2) { rings = move(eight(), by: [-apart / 2, grip]) + move(eight(), by: [apart / 2, grip]) }
  far_rings = extrude(far_rings_plan, post)
  let posts_at = grid(center: [(near_hole + far_hole) / 2, 0], count: [2, 2], step: [holes_along, holes_across])
  sketch post_plan on xy { posts = repeat(circle(d: post), at: posts_at) }
  posts = extrude(post_plan, post_h)
  // The tubes slide through, with room for glue.
  sketch bore_plan on yz { bores = circle(d: bore, center: [-apart / 2, grip]) + circle(d: bore, center: [apart / 2, grip]) }
  bores = cut(bore_plan)
  // A tripod's nut drops in from above and cannot turn.
  sketch nut_plan on xy(2 * grip) { pocket = polygon(ring(center: [0, 0], d: (nut_w + %s) / cos(30 deg), count: 6, start: 30 deg)) }
  nut_pocket = cut(nut_plan, depth: 2 * grip - floor_h)
  tripod_hole = hole(nut_pocket.floor, at: [0, 0], d: %s)
  // An M2 screw cuts its own thread in these.
  screw_holes = hole(posts.end, at: posts_at, d: %s, depth: %s)

  frame feet = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])
  frame print_bed = place(strips.start, at: [0, 0])
}""" % (PRINT, round(100 * tb.INFILL), round(100 * tb.INFILL), PLA % ", or under a hot computer", n(b.size[0]), n(b.apart), n(fb.PI_HOLES[1][0] - fb.PI_HOLES[0][0]), n(side), n(near - fb.PI_PAD / 2),
        n(fb.PI_PAD), n(b.pi_z + b.ring), n(tb.PLATE_MM), n(tb.NUT[0]), GRIP, n(b.rail), n(tb.BORE_MM), n(tb.NUT[2]), n(fb.PILOT_D), n(fb.SCREW_MM - fb.PI_T + 1.0)))
        assert abs(fb_ - fa - fb.PI_PAD) < 1e-9

    def nut(self):
        self.write("tripod_nut.part", """
part "Tripod nut" {
  material "304 stainless"
  color "#c3c8ce"
  bought
  designation "1/4 inch nut for a tripod's screw (20 threads to the inch, 7/16 inch across)"
  param across: length = %s "Across its flats"
  sketch plan on xy { nut = polygon(ring(center: [0, 0], d: across / cos(30 deg), count: 6, start: 30 deg)) - circle(d: 1/4 inch) }
  nut = extrude(plan, %s)
  frame under = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])
}""" % (n(tb.NUT[0]), n(tb.NUT[1])))

    def cable(self, side):
        """A camera's ribbon cable where it lies, in the design's own axes."""
        b, w, t = self.bar, CABLE_W, STRIP
        q = np.array([self.at(p) for p in b.ribbon(side)])
        out = np.sign(q[3, 0] - q[2, 0])                                       # which way along X it runs
        mouth, top = self.at(b.on_pi(0, 0, fb.PI_SOCKET_UP))[2], self.at((0, 0, b.lens_z + b.board_z[0]))[2] - 0.1        # it shows from one socket's mouth to the other's
        (x0, y0, _), (_, _, up), (x2, y2, z2), (x3, y3, z3), (x4, _, _), (_, y5, _), _ = q
        flat = lambda name, x, y, z, turned=0: "  sketch %s on yz(%s) { strip = move(turn(rect(%s, %s), %d deg), by: %s) }" % (name, n(x), n(w), n(t), turned, pt(y, z))
        along = lambda k: q[2] + k * (q[3] - q[2])
        if b.arrives(side) < 0:
            turns = [flat("turn_%d" % k, along(s)[0], *along(s)[1:], 30 * k) for k, s in enumerate(np.linspace(0.3, 0.7, 7))]
            way = "\n".join([flat("leaves", x2, y2, z2)] + turns + [flat("arrives", x3, y3, z3, 180)])
            way += "\n  first_half = loft([leaves, turn_0])\n  // Half a twist.  Without it the contacts would face away from this camera's board.\n  half_twist = loft([%s])\n  second_half = loft([turn_6, arrives])" % ", ".join("turn_%d" % k for k in range(7))
        else:
            way = "%s\n%s\n  way_over = loft([leaves, arrives])" % (flat("leaves", x2, y2, z2), flat("arrives", x3, y3, z3))
        u, v = out * w / 2, w / 2                                               # the fold runs from its near inner corner to its far outer one
        self.write("cable_%s.part" % side, """
part "Camera cable" {
  material "Polyimide" (density: 1420 kg/m3)
  color "#e3a53a"
  mass %s g
  bought
  designation "%s"

  // rough: its way is worked out, its shape is not.  Up out of the Pi's socket and over what stands on the Pi.
  sketch rise_plan on xz(%s) { strip = stroke([%s, %s, %s], width: %s) }
  rise = extrude(rise_plan, %s, both: true)
  // Along the bar to the camera's block.
%s
  // Flat on the block, and folded at 45 degrees to run back under the camera's board.
  sketch lies_plan on xy(%s) { strip = polygon([%s]) }
  lies = extrude(lies_plan, %s)
  sketch folded_plan on xy(%s) { strip = polygon([%s]) }
  folded = extrude(folded_plan, %s)
  // And up into the camera's socket.
  sketch end_plan on xz(%s) {
    strip = rect(%s, %s, center: [%s, %s])
    plug = rect(%s, 8, center: [%s, %s])
  }
  end = extrude(end_plan, %s)

  frame where = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])
}""" % (n(parts.CABLE_G), "Two camera cables for the Raspberry Pi 5, 22-pin to 15-pin, %d mm" % parts.CABLE_MM if side == "left" else "",
        n(-y0), pt(x0, mouth), pt(x0, up), pt(x2, z2), n(t), n(w), way,
        n(z3 - t / 2), ", ".join(pt(*p) for p in [(x3, y3 + v), (x3, y3 - v), (x4 - u, y3 - v), (x4 + u, y3 + v)]), n(t),
        n(z3 + t / 2), ", ".join(pt(*p) for p in [(x4 - u, y3 - v), (x4 + u, y3 + v), (x4 + u, y5 + t / 2), (x4 - u, y5 + t / 2)]), n(t),
        n(-y5 - t / 2), n(w), n(top - z3 - t / 2), n(x4), n((top + z3 + t / 2) / 2), n(fb.RIBBON_W), n(x4), n(top - 4), n(t)))

    # ------------------------------------------------------------ all of it
    def assembly(self):
        b, uses, lines = self.bar, [], []
        fwd, up, along = (0, 1, 0), (0, 0, 1), (1, 0, 0)

        def use(name, file, copies=1):
            uses.append('  use %s = part("%s.part"%s)' % (name, file, ", copies: %d" % copies if copies > 1 else ""))

        def join(name, body, frame, p, z, x):
            lines.append("  joint %s = fixed(world, %s.%s, same_way: true, offset_a: %s)" % (name, body, frame, self.place(p, z, x)))

        middle = b.length / 2
        use("tubes", "tube", 2), use("camera_blocks", "camera_block", 2), use("middle_block", "middle_block"), use("tripod_nut", "tripod_nut"), use("cameras", "camera", 2), use("camera_screws", "screw", 8)
        use("raspberry_pi", "raspberry_pi"), use("pi_screws", "screw", 4), use("cable_left", "cable_left"), use("cable_right", "cable_right")
        lines.append("  // The front tube, which the cameras look out over, and the back one.")
        for k, s in enumerate((1, -1)):
            join("tube_%d" % k, "tubes[%d]" % k, "middle", (middle, s * b.apart / 2, 0), along, fwd)
        lines.append("\n  // The three blocks they are glued into, and a camera on each of the outer two.  Seen from the front the camera's own left one is on the right.")
        join("middle", "middle_block", "feet", (middle, 0, -b.ring), up, along)
        join("nut", "tripod_nut", "under", (middle, 0, tb.PLATE_MM - b.ring), up, along)
        for k, x in enumerate(b.lenses[s] for s in ("left", "right")):
            join("block_%d" % k, "camera_blocks[%d]" % k, "on_tubes", (x, 0, 0), along, fwd)
            lines.append("  joint camera_%d = fixed(camera_blocks[%d].seat, cameras[%d].back, same_way: true)" % (k, k, k))
            for j, (h, z) in enumerate((h, z) for z in b.hole_z for h in (-1, 1)):
                join("camera_screw_%d" % (4 * k + j), "camera_screws[%d]" % (4 * k + j), "seat", (x + h * Module2.HOLE_PITCH[0] / 2, b.board_y + Module2.PCB_T, b.lens_z + z), fwd, (-1, 0, 0))
        lines.append("\n  // The computer on its four posts, its power socket to the back.")
        join("computer", "raspberry_pi", "back", b.on_pi(0, 0, -fb.PI_T), up, along)
        for k, q in enumerate(fb.PI_HOLES):
            join("pi_screw_%d" % k, "pi_screws[%d]" % k, "seat", b.on_pi(*q), up, along)
        lines.append("\n  // A cable to each camera.  They leave the Pi to opposite sides, so one of them needs half a twist.")
        for side in ("left", "right"):
            lines.append("  joint cable_way_%s = fixed(world, cable_%s.where, same_way: true)" % (side, side))
        self.write("main.asm", """
assembly "Two-tube camera bar" {
  // why: every place below comes out of the program that checked the bar's strength, its steadiness and its fit.  They belong together, so change them there.
%s

%s

  fit camera_threads = threaded(camera_screws, camera_blocks)
  fit pi_threads = threaded(pi_screws, middle_block)
}""" % ("\n".join(uses), "\n".join(lines)))

    def parts(self):
        self.tube(), self.camera_block(), self.middle_block(), self.nut(), self.camera(), self.computer(), self.screw(), self.cable("left"), self.cable("right"), self.assembly()


if __name__ == "__main__":
    sys.exit(save(TubePage(tb.TubeBar.of()), __doc__))
