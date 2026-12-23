"""The first bar as a 3D design: every part, and where each one goes.

    python3 sim/scripts/stereo/firstbar_cad.py FOLDER

Writes the files a "3D Builds" page on claude.ai is made of, which is where it
can be turned round, printed from and built from step by step.  No size is
typed here that stereo/firstbar.py works out, so the page and the checks are
about the same bar.

The design's axes: X from the camera's left to its right as one stands before
it, Y away from the one who looks, Z up from the table the bar stands on in its
four stands.  The bar's own x runs the other way and its y towards the viewer.
"""
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import numpy as np

from firstbar_guide import build_it, try_it
from stereo import firstbar as fb
from stereo.printed import octagon
from truss.spec import Module2

CABLE_W = 12.0                                                           # mm, a cable between its two ends
CARBON = 'material "Carbon fiber" (density: 1600 kg/m3, modulus: 150 GPa, ultimate: %.0f MPa)\n  color "#2a2c31"' % fb.ROD_MPA
PRINT, TOOL = "#e8743b", "#c9ced6"


def n(v):
    """A number as a person would write it."""
    return ("%.4f" % (float(v) + 0.0)).rstrip("0").rstrip(".").replace("-0", "-0") if abs(v) > 5e-5 else "0"


def pt(*v):
    return "[%s]" % ", ".join(n(x) for x in v)


def poly(q):
    return "polygon([%s])" % ", ".join(pt(*p) for p in q)


def b_edge(bar):
    """The lower edge of a camera's board, above the table."""
    return float(bar.board_z[0] + np.abs(bar.stand.extent[:, 1]).max())


class Page:
    """The bar's places in the design's axes, and the files written so far."""
    TABS = build_it, try_it

    def __init__(self, bar):
        self.bar, self.files = bar, {}
        self.high = float(np.abs(bar.stand.extent[:, 1]).max())            # the bar's middle above the table

    def at(self, p):
        """A place on the bar, in the design's axes."""
        x, y, z = p
        return np.array([self.bar.length / 2 - x, -y, z + self.high])

    @staticmethod
    def way(v):
        x, y, z = v
        return np.array([-x, -y, z])

    def place(self, p, z, x):
        """A frame at the bar's p, its z and x along these directions of the bar."""
        return "place(origin: %s, z: %s, x: %s)" % (pt(*self.at(p)), pt(*self.way(z)), pt(*self.way(x)))

    def glass(self, side):
        """The front of a camera's lens, in the design's axes."""
        b = self.bar
        return self.at((b.lenses[side], b.at["top"][0] + (b.d_chord + b.d_rung) / 2 + b.board_y + 8, 0))

    def write(self, name, text):
        self.files[name + ".txt"] = "partdown 2\n" + text.strip() + "\n"

    # ------------------------------------------------------------ the rods
    def rod(self, name, title, d, mm, why):
        self.write(name + ".part", """
part "%s" {
  %s
  made by saw then grind

  param d: length = %s "Diameter"
  param length: length = %s "Length to cut"

  // %s
  sketch section on yz { outline = circle(d: d) }
  rod = extrude(section, length, both: true)
  frame middle = place(origin: [0, 0, 0], z: [1, 0, 0], x: [0, 1, 0])
}""" % (title, CARBON, n(d), n(mm), why))

    # --------------------------------------------------------- what is printed
    def plate(self):
        """x across, y up, z towards the scene, from the lens's axis at the
        rungs' height."""
        b = self.bar
        h, (z0, z1), end = Module2.HOLE_PITCH[0] / 2, b.hole_z, Module2.HOLE_PAD / 2 + fb.LASH_MM / 2
        self.write("camera_plate.part", """
part "Camera plate" {
  material "PETG"
  color "%s"
  made by print(walls: 4, infill: 100)
  or made by print(walls: 4, infill: 100), material "PLA", warning "PLA goes soft in a car in the sun."

  param rung_d: length = %s "Rod behind each camera"
  param hole_step: length = %s "Camera's holes, side to side"
  param low_hole: length = %s "Lower holes, from the lens"
  param high_hole: length = %s "Upper holes, from the lens"
  param stand_off: length = %s "Room behind the camera's board"
  let rail_w = rung_d + %s
  let rail_t = rung_d / 2 + 2
  let screws = [[-hole_step / 2, low_hole], [hole_step / 2, low_hole], [-hole_step / 2, high_hole], [hole_step / 2, high_hole]]

  // The two rails lie on the rods.  Between the pillars there is room to tie each one on.
  sketch rail_plan on xy {
    rail = rect(rail_w, %s, center: [-hole_step / 2, (low_hole + high_hole) / 2], corner: 1)
    both = rail + mirror(rail, across: y)
  }
  rails = extrude(rail_plan, rail_t)
  // Two thin bars hold the rails the right way apart, low down, where they turn the rods least when they warm up.
  sketch bar_plan on xy {
    bar = rect(hole_step, %s, center: [0, low_hole])
    other = rect(hole_step, %s, center: [0, high_hole])
    bars = bar + other
  }
  bars = extrude(bar_plan, %s)
  // Four pillars keep the cable socket behind the camera clear of everything.
  sketch pillar_plan on xy { pillars = repeat(circle(d: %s), at: screws) }
  pillars = extrude(pillar_plan, rail_t + stand_off)
  // Half of each rod lies in the back of its rail.
  sketch groove_plan on xz(%s) { grooves = circle(d: rung_d + %s, center: [-hole_step / 2, 0]) + circle(d: rung_d + %s, center: [hole_step / 2, 0]) }
  grooves = cut(groove_plan, both: true, depth: 200)
  // An M2 screw cuts its own thread in these.
  screw_holes = hole(pillars.end, at: screws, d: %s, depth: %s)

  frame on_rungs = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])
  frame seat = place(origin: [0, 0, rail_t + stand_off], z: [0, 0, 1], x: [1, 0, 0])
  frame print_bed = place(rails.start, at: [0, 0])
}""" % (PRINT, n(b.d_rung), n(2 * h), n(z0), n(z1), n(fb.BOARD_BACK_MM), n(b.rail_w - b.d_rung), n(z1 - z0 + 2 * end), n(b.PLATE_BAR[0]), n(b.PLATE_BAR[0]),
        n(b.PLATE_BAR[1]), n(Module2.HOLE_PAD), n(0), n(fb.FIT_MM), n(fb.FIT_MM), n(fb.PILOT_D), n(fb.SCREW_MM - Module2.PCB_T + 1.0)))

    def bracket(self):
        """x towards the scene from the front long rods' axes, y up from the
        middle between them, z along the bar."""
        b = self.bar
        w, y, f, top, deep = b.bracket_w, b.bracket_y, b.foot_h / 2, b.side / 2, b.UPRIGHT
        high = (fb.PI_HOLES[2][1] - fb.PI_HOLES[0][1]) / 2
        eight = octagon(0, 0, w)
        self.write("pi_bracket.part", """
part "Computer bracket" {
  material "PETG"
  color "%s"
  made by print(walls: 4, infill: 60)
  or made by print(walls: 4, infill: 60), material "PLA", warning "PLA goes soft in a car in the sun, or under a hot computer."

  param rod_d: length = %s "Long rods"
  param rods_apart: length = %s "Long rods, middle to middle"
  param holes_apart: length = %s "Computer's holes, middle to middle"
  param wide: length = %s "Width"
  param stand_off: length = %s "Room behind the computer"
  let back = %s
  let front = back + %s
  let foot = rod_d / 2 + %s

  // One outline, printed lying on its side: an upright, and a foot on each of the two front rods.
  sketch side_view on xy {
    upright = rect(front - back, rods_apart + 2 * foot, center: [(front + back) / 2, 0], corner: 1)
    feet = rect(front, 2 * foot, center: [front / 2, rods_apart / 2]) + rect(front, 2 * foot, center: [front / 2, -rods_apart / 2])
    outline = upright + feet
  }
  body = extrude(side_view, wide, both: true)
  // A stud behind each of the computer's holes.  Eight sides, so that it prints lying down.
  sketch stud_plan on yz(back) { studs = repeat(%s, at: [[-holes_apart / 2, 0], [holes_apart / 2, 0]]) }
  studs = extrude(stud_plan, front - back + stand_off)
  // Half of each rod lies in a foot.
  sketch groove_plan on xy { grooves = circle(d: rod_d + %s, center: [0, rods_apart / 2]) + circle(d: rod_d + %s, center: [0, -rods_apart / 2]) }
  grooves = cut(groove_plan)
  // A cable tie goes through here and round the rod.
  sketch tie_plan on xz { way_through = rect(%s, %s, center: [back - %s, 0]) }
  tie_ways = cut(tie_plan)
  // An M2 screw cuts its own thread in these.
  screw_holes = hole(studs.end, at: [[-holes_apart / 2, 0], [holes_apart / 2, 0]], d: %s, depth: %s)

  frame on_rods = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])
  frame print_bed = place(body.start, at: [0, 0])
}""" % (PRINT, n(b.d_chord), n(b.side), n(2 * high), n(w), n(fb.BOARD_BACK_MM), n(y), n(deep), n(f - b.d_chord / 2), poly(eight), n(fb.FIT_MM), n(fb.FIT_MM),
        n(fb.TIE[1]), n(fb.TIE[0]), n(fb.TIE[1] / 2), n(fb.PILOT_D), n(fb.SCREW_MM - fb.PI_T + 1.0)))

    def stand(self):
        """x across the bar, y up from the table as the bar is glued, z along
        it."""
        b, t = self.bar, self.bar.STAND_THICK
        s = b.stand
        solid = [q.outline for q in s.solid]
        slots = [q.outline for q in s.holes[:3]]
        r = np.ptp(slots[0][:, 0]) / 2
        low, high, apart = b.stand_low, b.stand_low + b.side * np.sqrt(3) / 2, b.side
        half, tall = s.extent[1, 1], s.extent[1, 2]
        inner = half - b.STAND_WALL
        hold = r + 2 * fb.WALL_MM
        deep = b.d_chord / 4
        self.write("stand.part", """
part "Stand" {
  material "PETG"
  color "%s"
  made by print(walls: 3, infill: 15)
  or made by print(walls: 3, infill: 15), material "PLA"

  param rod_d: length = %s "Long rods"
  param rods_apart: length = %s "Long rods, middle to middle"
  param low: length = %s "Lowest rod above the table"
  param wall: length = %s "Wall"
  param thick: length = %s "Thickness"
  let high = low + rods_apart * sqrt(3) / 2
  let inner = %s
  let half = inner + wall
  let slot_w = rod_d + %s
  let hold = slot_w / 2 + %s
  let lip = rod_d / 4

  // A frame that touches the three long rods and nothing else, whichever side of the bar is up.
  sketch outline_plan on xy {
    floor = rect(2 * half, wall, center: [0, wall / 2])
    post = rect(2 * hold, low + lip, center: [0, (low + lip) / 2])
    side = rect(wall, high + lip, center: [inner + wall / 2, (high + lip) / 2])
    ledge = rect(half - rods_apart / 2 + hold, slot_w / 2 + wall / 2 + lip, center: [(half + rods_apart / 2 - hold) / 2, high + (lip - slot_w / 2 - wall / 2) / 2])
    brace = polygon([[half, wall / 2], [half, 3 * wall], [inner, 3 * wall], [inner - 2 * wall, wall], [inner - 2 * wall, wall / 2]])
    arm = side + ledge + brace
    solid = round(floor + post + arm + mirror(arm, across: y), 1.2)
    slot_low = slot(from: [0, low], to: [0, low + 4 * wall], width: slot_w)
    slot_high = slot(from: [rods_apart / 2, high], to: [rods_apart / 2, high + 4 * wall], width: slot_w)
    outline = solid - slot_low - slot_high - mirror(slot_high, across: y)
  }
  body = extrude(outline_plan, thick, both: true)
  // For a screw into a board, if tape does not hold it to the table.
  board_screws = hole(body.bottom, at: [[-rods_apart / 4, 0], [rods_apart / 4, 0]], d: 4, depth: wall)

  frame foot = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])
  frame print_bed = place(body.start, at: [0, 0])
}""" % (TOOL, n(b.d_chord), n(apart), n(low), n(b.STAND_WALL), n(t), n(inner), n(2 * r - b.d_chord), n(hold - r)))
        assert abs(tall - (high + deep)) < 1e-6 and len(solid) == 8

    # ------------------------------------------------------------ what is bought
    def camera(self):
        """x across, y up, z towards the scene, from the lens's axis at the
        back of the board."""
        lo, hi = self.bar.board_z
        w, holes = Module2.BOX[0], ", ".join(pt(s * Module2.HOLE_PITCH[0] / 2, z) for z in self.bar.hole_z for s in (-1, 1))
        across, up, proud = fb.CAMERA_SOCKET
        self.write("camera.part", """
part "Camera module" {
  material "Circuit board" (density: 1900 kg/m3)
  color "#1f7a45"
  mass %s g
  bought
  designation "Raspberry Pi Camera Module 2, two of the same (Module 3 has the same screw holes)"

  // rough: the parts on the board are drawn from photographs.  The board, its holes and the lens's place are off the maker's drawing.
  sketch board_plan on xy { outline = rect(%s, %s, center: [0, %s], corner: %s) }
  board = extrude(board_plan, %s)
  screw_holes = hole(board.top, at: [%s], d: %s)
  sketch housing_plan on board.top { housing = rect(%s, %s, corner: 0.6) }
  housing = extrude(housing_plan, %s)
  sketch barrel_plan on housing.top { barrel = circle(d: 7.2) }
  barrel = extrude(barrel_plan, 2.4)
  sketch glass_plan on barrel.top { glass = circle(d: %s) }
  glass = cut(glass_plan, depth: 0.7)
  sketch flex_plan on board.top { flex = rect(6, 5.4, center: [0, 6.6]) }
  flex = extrude(flex_plan, 0.3)
  sketch plug_plan on board.top { plug = rect(9.6, 2.8, center: [0, 10.4]) }
  plug = extrude(plug_plan, 1.2)
  // The cable goes in from below, so the picture is the right way up.
  sketch socket_plan on xy { socket = rect(%s, %s, center: [0, %s]) }
  socket = extrude(socket_plan, %s, down: true)

  color housing "#17181a"
  color barrel "#17181a"
  color glass.floor "#39415c"
  color glass.walls "#17181a"
  color flex "#c98a2b"
  color plug "#2a2520"
  color socket "#e9e4d8"

  frame back = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])
  frame screw_seats = axis(screw_holes, at: board.top)
}""" % (n(self.bar.camera.mass_g), n(w), n(hi - lo), n((lo + hi) / 2), n(Module2.CORNER_R), n(Module2.PCB_T), holes, n(Module2.HOLE_D), n(Module2.CASE[0]), n(Module2.CASE[1]),
        n(Module2.CASE_PROUD), n(Module2.LENS_D), n(across), n(up), n(lo + up / 2), n(proud)))

    def computer(self):
        """x and y as on the Pi's own drawing, z out from the side its parts
        are on, from the back of the board."""
        (w, h), t = fb.PI_BOARD, fb.PI_T
        sx, sy = fb.PI_SOCKETS
        self.write("raspberry_pi.part", """
part "Raspberry Pi 5" {
  material "Circuit board" (density: 1900 kg/m3)
  color "#13663b"
  mass %s g
  bought
  designation "Raspberry Pi 5"

  // rough: what stands on the board is drawn from photographs, the two camera sockets too.  The outline, the holes and the plugs' places are off the maker's drawing.
  sketch board_plan on xy { outline = rect(%s, %s, center: %s, corner: 3) }
  board = extrude(board_plan, %s)
  screw_holes = hole(board.top, at: [%s], d: 2.7)
  sketch usb_plan on board.top { usb = rect(17.5, 13.2, center: [79.25, 29.1]) + rect(17.5, 13.2, center: [79.25, 47]) }
  usb = extrude(usb_plan, %s)
  sketch network_plan on board.top { network = rect(21.3, 16, center: [77.35, 10.2]) }
  network = extrude(network_plan, 13.5)
  sketch usb_mouth_plan on usb.right { mouths = repeat(rect(11.6, 5, center: [0, 0]), at: [[29.1, 6.3], [29.1, 13.4], [47, 6.3], [47, 13.4]]) }
  usb_mouths = cut(usb_mouth_plan, depth: 6)
  sketch network_mouth_plan on network.right { mouth = rect(11.8, 9.4, center: [10.2, 8.4]) }
  network_mouth = cut(network_mouth_plan, depth: 8)
  sketch plugs_plan on board.top { plugs = rect(9, 7.4, center: [11.2, 2.4]) + rect(7, 7.6, center: [25.8, 2.4]) + rect(7, 7.6, center: [39.2, 2.4]) }
  plugs = extrude(plugs_plan, 3.2)
  sketch sockets_plan on board.top { sockets = rect(4.2, 15, center: %s) + rect(4.2, 15, center: %s) }
  camera_sockets = extrude(sockets_plan, %s)
  sketch pins_base on board.top { base = rect(50.8, 5, center: [32.5, 52.5]) }
  pin_base = extrude(pins_base, 2.5)
  sketch pins_plan on pin_base.top { pins = repeat(rect(0.7, 0.7), at: grid(center: [32.5, 52.5], count: [20, 2], step: [2.54, 2.54])) }
  pins = extrude(pins_plan, 6)
  sketch chip_plan on board.top { chip = rect(17, 17, center: [29, 31], corner: 0.5) }
  chip = extrude(chip_plan, 2.2)
  sketch memory_plan on board.top { memory = rect(12.4, 15, center: [47, 33]) + rect(12, 12, center: [60, 30]) }
  memory = extrude(memory_plan, 1)
  sketch card_plan on xy { card = rect(13, 12, center: [6, %s]) }
  card_slot = extrude(card_plan, 1.6, down: true)

  color usb "#b9bec4"
  color usb_mouths "#1b4fa0"
  color network "#b9bec4"
  color network_mouth "#1a1b1d"
  color plugs "#b9bec4"
  color camera_sockets "#e9e4d8"
  color pin_base "#1a1b1d"
  color pins "#d9b44a"
  color chip "#c7ccd1"
  color memory "#1a1b1d"
  color card_slot "#b9bec4"

  frame back = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])
  frame screw_seats = axis(screw_holes, at: board.top)
}""" % (n(fb.parts.PI5_G), n(w), n(h), pt(w / 2, h / 2), n(t), ", ".join(pt(*q) for q in fb.PI_HOLES), n(fb.PI_TALLEST), pt(sx - fb.PI_SOCKET_APART / 2, sy), pt(sx + fb.PI_SOCKET_APART / 2, sy), n(fb.PI_SOCKET_UP), n(h / 2)))

    def cable(self, side):
        """A camera's ribbon cable where it lies, in the design's own axes."""
        b, thick, wide, lo = self.bar, 0.3, CABLE_W, b_edge(self.bar)
        q = np.array([self.at(p) for p in b.ribbon(side)])
        q = q[np.r_[True, np.any(np.diff(q, axis=0), axis=1)]]
        out = np.sign(q[-1, 0] - q[0, 0])                                  # which way along X it runs
        q[0, 1] = self.at(b.on_pi(0, 0, fb.PI_SOCKET_UP))[1]               # it shows from the mouth of the socket on
        z, end, y1 = q[0, 2], q[-1, 0], q[-1, 1]
        # straight out of the socket first, and square to the camera at the fold
        way = np.r_[q[:1, :2], q[:1, :2] - [0, 1.5], q[1:-2, :2], [[end - 2 * out * wide, y1], [end - out * wide / 2, y1]]]
        run, twist = "", ""
        if b.arrives(side) < 0:
            a, c = way[-3], way[-2]
            stops = [np.array([a[0] + (c[0] - a[0]) * k, (a[1] + c[1]) / 2]) for k in np.linspace(0.3, 0.7, 7)]
            square = [out * wide, 0]
            way = [np.r_[way[:-2], [stops[0] - square, stops[0]]], np.r_[[stops[-1], stops[-1] + square], way[-2:]]]
            turned = ["  sketch turn_%d on yz(%s) { strip = move(turn(rect(%s, %s), %d deg), by: %s) }" % (k, n(x), n(thick), n(wide), 30 * k, pt(y, z)) for k, (x, y) in enumerate(stops)]
            twist = "\n  // Half a twist.  Without it the contacts would face away from this camera's board.\n%s\n  half_twist = loft([%s])" % (
                "\n".join(turned), ", ".join("turn_%d" % k for k in range(7)))
        else:
            way = [way]
        for k, w in enumerate(way):
            run += "\n  sketch run_%d on xy(%s) { strip = stroke([%s], width: %s) }\n  straight_%d = extrude(run_%d, %s)" % (k, n(z - wide / 2), ", ".join(pt(*v) for v in w), n(thick), k, k, n(wide))
        u, top = out * wide / 2, lo - 0.1
        self.write("cable_%s.part" % side, """
part "Camera cable" {
  material "Polyimide" (density: 1420 kg/m3)
  color "#e3a53a"
  mass %s g
  bought
  designation "%s"

  // rough: its way is worked out, its shape is not.  From the Pi's socket along the front of the bar.%s%s
  // Folded once at 45 degrees, which turns it up into the camera's socket.
  sketch end_plan on xz(%s) {
    fold = polygon([%s])
    plug = rect(%s, 8, center: [%s, %s])
  }
  end = extrude(end_plan, %s)

  frame where = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])
}""" % (n(fb.parts.CABLE_G), "Two camera cables for the Raspberry Pi 5, 22-pin to 15-pin, %d mm" % fb.parts.CABLE_MM if side == "left" else "", run, twist, n(-y1 - thick / 2),
        ", ".join(pt(*v) for v in [(end - u, z - wide / 2), (end + u, z + wide / 2), (end + u, top), (end - u, top)]), n(fb.RIBBON_W), n(end), n(top - 4), n(thick)))

    def screw(self):
        self.write("screw.part", """
part "Small screw" {
  material "304 stainless"
  color "#c3c8ce"
  bought
  designation "M2 × 6 mm pan-head screws for plastic"
  param length: length = %s "Length"
  sketch shank_plan on xy { shank = circle(d: %s) }
  shank = extrude(shank_plan, length, down: true)
  sketch head_plan on xy { head = circle(d: 3.8) }
  head = extrude(head_plan, 1.4)
  dome = fillet(edges(head.top, head.sides), 0.8)
  sketch cross_plan on xy(1.4) { cross = rect(2, 0.5) + rect(0.5, 2) }
  cross = cut(cross_plan, depth: 0.7)
  frame seat = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])
}""" % (n(fb.SCREW_MM), n(fb.SCREW_D)))

    def tie(self):
        b, thick = self.bar, 1.1
        r, f, y = b.d_chord / 2, b.foot_h / 2 + 0.05, b.bracket_y - fb.TIE[1] + 0.05
        self.write("cable_tie.part", """
part "Cable tie" {
  material "PA12"
  color "#f2f1ec"
  bought
  designation "Cable ties, 2.5 × 100 mm"
  // rough: drawn closed and its tail cut off.  It goes round a long rod and through the foot of a bracket.
  sketch loop_plan on xy {
    hole_ = rect(%s, %s, center: [%s, 0])
    band = offset(hole_, %s)
    head = rect(4.6, 3.4, center: [%s, %s], corner: 0.4)
    outline = band + head - hole_
  }
  loop = extrude(loop_plan, 2.5, both: true)
  frame round_rod = place(origin: [0, 0, 0], z: [0, 0, 1], x: [1, 0, 0])
}""" % (n(y + r), n(2 * f), n((y - r) / 2), n(thick), n(-0.6), n(f + thick + 1.2)))

    # ------------------------------------------------------------ all of it
    def assembly(self):
        b, uses, lines = self.bar, [], []
        fwd, up, along = (0, 1, 0), (0, 0, 1), (1, 0, 0)

        def use(name, file, copies):
            uses.append('  use %s = part("%s.part"%s)' % (name, file, ", copies: %d" % copies if copies > 1 else ""))

        def join(name, body, frame, p, z, x):
            lines.append("  joint %s = fixed(world, %s.%s, same_way: true, offset_a: %s)" % (name, body, frame, self.place(p, z, x)))

        kinds = {}
        for r in b.rods_laid:
            key = {"chord": "long_rods", "rung": "camera_rungs", "tie": "end_ties"}.get(r.kind) or "%s_%s" % (r.face, "short" if r.cut < max(q.cut for q in b.of_kind("web")) - 1 else "diagonals")
            kinds.setdefault(key, []).append(r)
        said = {"long_rods": "The three long rods, one at each corner of the triangle.", "camera_rungs": "Two short thick rods behind each camera.",
                "front_diagonals": "The zigzag of the front side.", "front_short": "The two front diagonals beside the cameras are shorter.",
                "under_diagonals": "The zigzag of the underside.", "over_diagonals": "The zigzag of the top side.", "end_ties": "A straight rod closes each end of the top side."}
        files = {"long_rods": "long_rod", "camera_rungs": "camera_rung", "front_short": "short_diagonal", "end_ties": "end_tie"}
        for key, rods in kinds.items():
            use(key, files.get(key, "diagonal"), len(rods))
            lines.append("\n  // %s" % said[key])
            for k, r in enumerate(rods):
                axis = (r.p1 - r.p0) / r.cut
                side = np.array([0, *b.out(r.face)]) if r.face else np.array(up, float)
                join("%s_%d" % (key, k), "%s[%d]" % (key, k), "middle", (r.p0 + r.p1) / 2, axis, side)
        # a camera on its plate at each end, seen from the front: the right camera stands on the viewer's left
        front = b.at["top"][0]
        use("camera_plates", "camera_plate", 2), use("cameras", "camera", 2)
        use("camera_screws", "screw", 8), use("pi_brackets", "pi_bracket", 2), use("pi_ties", "cable_tie", 4), use("raspberry_pi", "raspberry_pi", 1), use("pi_screws", "screw", 4), use("stands", "stand", 4)
        lines.append("\n  // The cameras on their plates.  Seen from the front the camera's own left one is on the right.")
        for k, x in enumerate(b.lenses[s] for s in ("left", "right")):
            join("plate_%d" % k, "camera_plates[%d]" % k, "on_rungs", (x, front + (b.d_chord + b.d_rung) / 2, 0), fwd, (-1, 0, 0))
            lines.append("  joint camera_%d = fixed(camera_plates[%d].seat, cameras[%d].back, same_way: true)" % (k, k, k))
            for j, (h, z) in enumerate((h, z) for z in b.hole_z for h in (-1, 1)):
                join("camera_screw_%d" % (4 * k + j), "camera_screws[%d]" % (4 * k + j), "seat",
                     (x + h * Module2.HOLE_PITCH[0] / 2, front + (b.d_chord + b.d_rung) / 2 + b.board_y + Module2.PCB_T, z), fwd, (-1, 0, 0))
        lines.append("\n  // The computer on its two brackets, which are tied to the front rods, one tight and one loose.")
        for k, x in enumerate(b.columns):
            join("bracket_%d" % k, "pi_brackets[%d]" % k, "on_rods", (x, front, 0), along, fwd)
            for j, s in enumerate((-1, 1)):
                # the tie's head looks outwards, up on the upper rod and down on the lower
                join("tie_%d" % (2 * k + j), "pi_ties[%d]" % (2 * k + j), "round_rod", (x, front, s * b.side / 2), (s, 0, 0), fwd)
        join("computer", "raspberry_pi", "back", b.on_pi(0, 0, -fb.PI_T), fwd, (-1, 0, 0))
        for k, q in enumerate(fb.PI_HOLES):
            join("pi_screw_%d" % k, "pi_screws[%d]" % k, "seat", b.on_pi(*q), fwd, (-1, 0, 0))
        lines.append("\n  // A cable to each camera.  They leave the Pi to opposite sides, so one of them needs half a twist.")
        for side in ("left", "right"):
            use("cable_" + side, "cable_" + side, 1)
            lines.append("  joint cable_way_%s = fixed(world, cable_%s.where, same_way: true)" % (side, side))
        lines.append("\n  // The finished bar stands in the four stands it was glued in, laid on their sides.")
        R = b.side / np.sqrt(3)
        for k, x in enumerate(b.stand_at()):
            join("stand_%d" % k, "stands[%d]" % k, "foot", (x, -(b.stand_low + R), 0), along, (0, 0, -1))
        self.write("main.asm", """
assembly "First truss bar" {
  // why: every place below comes out of the program that checked the bar's strength, its steadiness and its fit.  They belong together, so change them there.
%s
%s

  fit camera_threads = threaded(camera_screws, camera_plates)
  fit pi_threads = threaded(pi_screws, pi_brackets)
}""" % ("\n".join(uses), "\n".join(lines)))

    def parts(self):
        b = self.bar
        size = lambda kind, short=False: {round(r.cut, 4): r for r in b.of_kind(kind)}
        web = sorted(size("web"))
        up = lambda v: float(np.ceil(v - 1e-6))
        self.rod("long_rod", "Long rod", b.d_chord, b.length, "One of the three that carry the bar.")
        self.rod("camera_rung", "Camera rung", b.d_rung, up(max(size("rung"))), "Thick on purpose: a warm camera plate twists a thin rod and turns the camera with it.")
        self.rod("diagonal", "Diagonal", b.d_diag, up(web[-1]), "Laid across the outside of two long rods, and a rod's thickness past each.")
        self.rod("short_diagonal", "Short diagonal", b.d_diag, up(web[0]), "It starts beside the camera, not under it.")
        self.rod("end_tie", "End tie", b.d_diag, up(max(size("tie"))), "Holds the one long rod that no diagonal holds at its end.")
        self.plate(), self.bracket(), self.stand(), self.camera(), self.computer(), self.screw(), self.tie(), self.cable("left"), self.cable("right"), self.assembly()

    def all(self):
        """{file: what it says}"""
        self.parts()
        for tab in self.TABS:
            self.files[tab.__name__ + ".tab.txt"] = json.dumps(tab(self), indent=1, ensure_ascii=False) + "\n"
        return self.files


def bodies(files):
    """(the bodies that main.asm uses, those it gives a place, {part file: how
    many of them}), each a Counter."""
    whole, used, many = files["main.asm.txt"], Counter(), Counter()
    for name, file, n_ in re.findall(r'use (\w+) = part\("(\w+\.part)"(?:, copies: (\d+))?\)', whole):
        used.update(name + ("[%d]" % k if n_ else "") for k in range(int(n_ or 1)))
        many[file] += int(n_ or 1)
    return used, Counter(re.findall(r"joint \w+ = fixed\([^,]+, (\w+(?:\[\d+\])?)\.\w+, same_way", whole)), many


def save(page, about):
    """The page's files into the folder named on the command line."""
    if len(sys.argv) != 2:
        print(about)
        return 1
    os.makedirs(sys.argv[1], exist_ok=True)
    for name, text in page.all().items():
        with open(os.path.join(sys.argv[1], name), "w") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(save(Page(fb.first()), __doc__))
