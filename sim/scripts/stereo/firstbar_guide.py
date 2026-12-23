"""How to make the first bar, step by step: the words and the moving pictures
that firstbar_cad.py puts beside its 3D design.

Every length and count in the words is worked out from the bar.  Near and far
are as the page shows the bar while it is glued: the rod that will be the top
one of the finished camera lies far from the reader, and every new side is
reached by rolling the bar away from them.
"""
from math import ceil, sqrt

import numpy as np

from stereo import firstbar as fb
from truss.spec import Module2

ROD, THREAD, STAND = "#2a2c31", "#efe6cf", "#c9ced6"
FRONT, UNDER, OVER = "-y", [0, 0.5, -sqrt(3) / 2], [0, 0.5, sqrt(3) / 2]     # what is up while each side is laid


def mm(v):
    """A length as it is read off a ruler."""
    return ("%.1f" % v).rstrip("0").rstrip(".")


def numbers(v):
    return [numbers(x) for x in v] if isinstance(v, (list, tuple, np.ndarray)) else round(float(v), 3)


# ============================================================ MOVING PICTURES
def stand_outline(bar):
    """The stand from its side, one closed line: (across, up from the table)."""
    s, w, t = bar.stand, bar.STAND_WALL, bar.side / 2
    slot = s.holes[1].outline
    r, floor, top = np.ptp(slot[:, 0]) / 2, slot[:, 1].min(), s.extent[1, 2]
    half, hold, foot = s.extent[1, 1], r + 2 * fb.WALL_MM, bar.stand_low - r
    lip = top - bar.stand_low - bar.side * sqrt(3) / 2 + bar.stand_low
    right = [(half, 0), (half, top), (t + r, top), (t + r, floor), (t - r, floor), (t - r, top), (t - hold, top), (t - hold, floor - w / 2), (half - w, floor - w / 2),
             (half - w, 3 * w), (half - 3 * w, w), (hold, w), (hold, lip), (r, lip), (r, foot)]
    return right + [(-x, z) for x, z in right[::-1]]


def marked_rods(bar):
    """The three long rods around the bar's middle line, two of them up, with
    a ring at every mark."""
    pieces, R, half = [], bar.d_chord / 2 + 0.2, bar.length / 2
    for a in np.radians([30, 150, 270]):
        y, z = bar.side / sqrt(3) * np.array([np.cos(a), np.sin(a)])
        pieces.append({"rod": numbers([[-half, y, z], [half, y, z]]), "d": bar.d_chord, "color": ROD})
        pieces += [{"rod": numbers([[half - x - 1, y, z], [half - x + 1, y, z]]), "d": 2 * R, "color": "#ffffff"} for x in bar.stations]
    return pieces


def in_the_stands(bar, turn, lift, what=({"work": True, "at": [0, 0, "-h / 2"]},)):
    """The stands on the table, and the bar in them: turned by `turn` degrees
    and `lift` of the way out, both while t goes from 0 to 1."""
    q = numbers(stand_outline(bar))
    stands = [{"plate": q, "thick": bar.STAND_THICK, "at": numbers([bar.length / 2 - x, 0, 0]), "turn": [0, 0, 90], "color": STAND} for x in bar.stand_at()]
    return {"pieces": stands + [{"at": [0, 0, "%s + 70 * (%s)" % (mm(bar.stand_low + bar.side / sqrt(3)), lift)], "turn": [turn, 0, 0], "pieces": list(what)}]}


def one_joint(bar):
    """Two thin rods over a thick one, and a thread that goes round them six
    times, three one way and three the other."""
    R, r, half = bar.d_chord / 2, bar.d_diag / 2, bar.beside
    a = bar.lean(bar.pitch - 2 * bar.beside)
    way, over, z = np.array([np.cos(a), np.sin(a)]), R + r, 12.0
    pieces = [{"rod": numbers([[-26, 0, z], [26, 0, z]]), "d": bar.d_chord, "color": ROD}]
    for s in (1, -1):
        ends = [[s * (half + way[0] * k), way[1] * k, z + over] for k in (-bar.past / way[1], 30)]
        pieces.append({"rod": numbers(ends), "d": bar.d_diag, "color": ROD})
    q = np.linspace(0, 2 * np.pi, 21)
    for k in range(6):
        lean, along = (1, -1)[k // 3], 1.1 * (k % 3 - 1)
        y, up = (R + 0.5) * np.cos(q), np.where(np.sin(q) > 0, (R + 2 * r + 0.4) * np.sin(q), (R + 0.4) * np.sin(q))
        path = np.stack([along + lean * (half + 1.5) * np.cos(q), y * (1 + 0.25 * np.abs(np.cos(q))), z + up], 1)
        pieces.append({"rod": numbers(path), "d": 0.5, "color": THREAD, "show": "t - %.2f" % (0.1 + 0.11 * k)})
    return {"pieces": pieces}


# ================================================================== THE WORDS
# What both bars' guides say in the same words.
CAMERAS_FIRST = {"title": "Try the cameras first", "note": "Set the Raspberry Pi up as sim/stereo/README.md says. Plug both cameras into it and start the program, as in the last step.\n"
                 "See both pictures on your phone before you cut anything.\nThe two cameras must be the same kind, bought together."}
EPOXY = {"name": "Slow epoxy", "note": "Such as Araldite Standard. Not the five-minute kind.", "count": 1}
ALCOHOL = {"name": "Rubbing alcohol and cloths"}
CARD = {"name": "microSD card, 32 GB", "count": 1}
POWER = {"name": "USB-C charger or power bank", "note": "5 V and at least 3 A.", "count": 1}
FILAMENT = {"name": "{material} filament", "note": "About {grams as mass}, for: {parts}", "inputs": ["material = PETG or PLA or ABS"]}
PLUG_IN = ("Plug a cable into each camera", "Pull out the black clip of the camera's socket.\nPush the wide end of the cable in, its metal contacts towards the camera's board, and close the clip.")
START = ("On the Pi, in the folder sim: python3 -m stereo.field live\n"
         "Open the address it shows on your phone and do what the page says: a printed chessboard first, then five steps outdoors.")


def build_it(page):
    """The page that says how to make it, as the design's own format has it."""
    b = page.bar
    marks = b.stations
    plate, half = b.plate.extent[:, 2], b.of_kind("rung")[0].cut / 2
    between = ["%d and %d" % (k, k + 1) for k in np.searchsorted(marks, b.stand_at())]
    first = sum(q[0].face == "front" for *_, q in b.ties)
    ties, middle = len(b.ties), int(np.abs(marks - b.length / 2).argmin()) + 1
    webs = b.of_kind("web")
    short = sum(r.cut < max(q.cut for q in webs) - 1 for r in webs)
    tie_out = abs(b.of_kind("tie")[0].a[1] - marks[0])
    sticks, under_pi = b.past - b.d_chord / 2, b.on_pi(0, 0)[2] + page.high
    bucket = ceil(2 * b.tie_kg)                      # what a joint carries when a camera is pressed as hard as the bar has to take, twice over

    def joints(face):
        """Where a side's rods cross the thick ones, in the design's axes."""
        out = []
        for r in b.rods_laid:
            if r.face == face:
                for c, x in (r.a, r.b):
                    y, z = b.at[c]
                    oy, oz = b.out(face)
                    out.append(numbers(page.at((x, y + oy * b.d_chord / 2, z + oz * b.d_chord / 2))))
        return out

    def tack(face):
        return {"tool": "glue", "does": "glue", "at": joints(face), "d": 3}

    pattern = "Tips lie on the far rod at the odd marks and on the near rod at the even ones."
    return {
        "title": "Build it", "about": "Cut the rods, print the holders, glue the bar", "show": "build", "format": "3.140",
        "flexible": ["cable_left", "cable_right", "pi_ties"],
        "tools": ["Fine hacksaw, 32 teeth per inch", "1 m ruler or tape measure", "White or silver pen", "Small cross-head screwdriver", "Scissors", "Small brush", "3D printer"],
        "buy": [
            {"name": "Carbon fibre rod, %s mm × 1 m" % mm(b.d_chord), "size": ["1000 mm", "%s mm" % mm(b.d_chord), "%s mm" % mm(b.d_chord)], "color": ROD, "kerf": "1 mm", "holdable": ["40 mm", "0 mm"],
             "pieces": ["long_rod.part", "camera_rung.part"], "note": "Solid rod, not tube. Often sold in pairs.",
             "step": {"mark": {"title": "Measure the thick rods", "note": "Wrap a turn of masking tape where each cut goes, and draw the line on the tape.\nThe tape also keeps the end from splintering.", "do": "tape_measure"},
                      "title": "Cut the thick rods", "do": {"tool": "hacksaw", "in": "clamps"},
                      "note": "Mask, gloves and glasses on: the dust is bad for lungs and the splinters go into fingers.\nHold the rod down on a board, with the cut just past the edge.\nSaw lightly and turn the rod as you go.\nWipe the dust up with a wet cloth. It conducts electricity, so keep it away from the Pi."}},
            {"name": "Carbon fibre rod, %s mm × 1 m" % mm(b.d_diag), "size": ["1000 mm", "%s mm" % mm(b.d_diag), "%s mm" % mm(b.d_diag)], "color": ROD, "kerf": "1 mm", "holdable": ["40 mm", "0 mm"], "spare": 1,
             "pieces": ["diagonal.part", "short_diagonal.part", "end_tie.part"], "note": "Solid rod, not tube. One is spare: thin rods snap.",
             "step": {"mark": {"title": "Measure the thin rods", "note": "Tape and line again.\nKeep the lengths apart. The %d short diagonals go beside the cameras." % short, "do": "tape_measure"},
                      "title": "Cut the thin rods", "do": {"tool": "hacksaw", "in": "clamps"}, "note": "The same way as the thick ones.\nA piece that comes out a millimetre long or short still fits."}},
            {"name": FILAMENT["name"], "parts": ["camera_plate.part", "pi_bracket.part", "stand.part"], **FILAMENT},
            EPOXY,
            {"name": "Thin superglue", "note": "It holds the rods while you tie them.", "count": 1},
            {"name": "Strong polyester thread, 50 m", "note": "Not waxed: wax keeps the glue out.", "count": 1},
            {"name": "Sandpaper, 240 grit", "note": "The kind that may get wet.", "count": 2},
            ALCOHOL,
            {"name": "Masking tape and double-sided tape"},
            {"name": "Dust mask (N95), safety glasses, thin gloves"},
            CARD,
            POWER,
            {"name": "USB-C cable with an angled plug", "note": "There are %d mm under the Pi when the bar stands on a table." % under_pi, "count": 1},
        ],
        "before": [
            CAMERAS_FIRST,
            {"title": "Glue two test joints", "note": "Nobody has built this bar yet, and its strength is only calculated. So test the joints before you cut everything.\n"
             "Cut a hand's length of thin rod and two finger-long pieces of thick rod. Sand them, tie and glue a thick piece across each end of the thin one as in the steps below, and wait a day.\n"
             "Lay the upper piece over a gap two fingers wide. Hang a bucket from the lower one, just above the floor, with a string on each side of the thin rod. Pour in %d litres of water.\n"
             "If a joint slips, sand more, tie tighter and test again. In the bar a joint is meant to carry half of that." % bucket},
        ],
        "making": [
            {"parts": ["long_rod.part", "camera_rung.part", "diagonal.part", "short_diagonal.part", "end_tie.part"], "steps": [
                {"title": "Sand every rod dull", "note": "Rub each piece with wet 240 grit paper until no shine is left. Glue does not hold on the shiny skin.\nWipe with alcohol until the cloth stays clean.\nFrom now on touch the rods only with clean gloves.",
                 "do": [{"tool": "sandpaper", "on": "all"}, {"tool": "rag", "does": "nothing", "on": "all"}]}]},
            {"parts": ["stand.part", "camera_plate.part", "pi_bracket.part"], "steps": [
                {"title": "Print one stand first", "note": "A long rod should drop into its slots and lift out by itself.\nThen print the other three, the two camera plates and the two computer brackets.\nNothing needs supports.", "do": "printer_3d"}]},
        ],
        "steps": [
            {"title": "Glue two camera ladders",
             "note": "Lay a camera plate on its four posts and brush epoxy into both grooves.\nPress a camera rung into each, so that %d mm stick out at one end and %d mm at the other.\nTie each rung to the plate, between the posts.\nMake a second one just like it. Let both harden for a day."
             % (round(half - plate[1]), round(half + plate[0])),
             "moves": [{"add": "camera_rungs", "on": "camera_plates", "from": "+y", "up": "+y", "glue": True}]},
            {"title": "Mark the three long rods",
             "note": "Lay them side by side with their ends against a book, and tape them together.\nDraw a line across all three at %s mm, then one every %s mm. That makes %d marks, the last at %s mm.\nA white or silver pen shows on black."
             % (mm(marks[0]), mm(b.pitch), len(marks), mm(marks[-1])),
             "moves": [{"add": ["long_rods[1]", "long_rods[2]"], "on": "long_rods[0]", "from": FRONT, "up": FRONT}],
             "do": {"tool": "ruler", "along": [numbers([page.at((x, b.at[c][0] + b.d_chord / 2, b.at[c][1] - 2)), page.at((x, b.at[c][0] + b.d_chord / 2, b.at[c][1] + 2))]) for c in ("top", "bottom") for x in marks], "d": 0.6}},
            {"title": "Lay them in the four stands",
             "note": "Fix the stands to a flat table with double-sided tape, halfway between marks %s and %s.\nLay the rods in, all three ends against a book so that the marks line up.\nLook along them. They have to lie straight by themselves.\nTape over a slot keeps a rod from lifting." % (", ".join(between[:-1]), between[-1]),
             "do": {"tool": "stands_down", "does": "nothing"}},
            {"title": "Lay a ladder at each end",
             "note": "Across the two upper rods, posts up, with the longer ends towards you.\nThe outer rung goes %s mm from the ends of the long rods.\nA drop of superglue on each crossing holds it." % mm(b.of_kind("rung")[0].a[1]),
             "moves": [{"add": "camera_plates", "on": "long_rods", "from": FRONT}]},
            {"title": "Lay the first zigzag",
             "note": "%d diagonals, and a short one at each end that starts beside the ladder.\n%s\nTwo tips meet at a mark: lay one on each side of the line, with just room for a thin rod between them. They stick out about %d mm past the thick rod.\nSuperglue every crossing."
             % (sum(r.kind == "web" and r.face == "front" for r in b.rods_laid) - short, pattern, round(sticks)),
             "moves": [{"add": ["front_short", "front_diagonals"], "on": "long_rods", "from": FRONT}], "do": tack("front")},
            {"title": "Tie every crossing",
             "note": "Wind the thread three times over the crossing one way and three times the other, so that it makes an X.\nWhere two tips meet, take both in one tie.\nPull it tight, knot it and cut it off.\nThis side has %d ties, the whole bar %d." % (first, ties),
             "do": {"tool": "one_joint", "does": "nothing"}},
            {"title": "Roll it and lay the second side",
             "note": "Lift the bar out, roll it a third of a turn away from you and lay it back in.\n%d diagonals this time. %s\nSuperglue, then tie." % (b.bays, pattern),
             "moves": [{"on": "long_rods", "up": numbers(UNDER)}, {"add": "under_diagonals", "on": "long_rods", "from": numbers(UNDER)}], "do": [{"tool": "stands_roll", "does": "nothing"}, tack("under")]},
            {"title": "Roll it again for the last side",
             "note": "Away from you once more, and the same %d diagonals.\nThen lay an end tie straight across at each end, %d mm outside the last mark. On the far rod it shares a tie with the tip beside it.\nSuperglue, then tie." % (b.bays, round(tie_out)),
             "moves": [{"on": "long_rods", "up": numbers(OVER)}, {"add": ["over_diagonals", "end_ties"], "on": "long_rods", "from": numbers(OVER)}], "do": [{"tool": "stands_roll", "does": "nothing"}, tack("over")]},
            {"title": "Glue all %d ties" % ties,
             "note": "Mix about 10 g of slow epoxy. Brush it into every tie until the thread is soaked and shines.\nPut a drop on every cut end, so that it cannot splinter.\nRoll the bar as you go, and keep the glue off the stands.\nLeave it in them for a full day.",
             "do": [{"tool": "fine_brush", "does": "glue", "at": joints("over"), "d": 5}, "timer"]},
            {"title": PLUG_IN[0], "note": PLUG_IN[1],
             "moves": [{"on": "camera_plates", "up": FRONT}, {"add": "cable_left", "on": "cameras[0]", "from": "-z"}, {"add": "cable_right", "on": "cameras[1]", "from": "-z"}]},
            {"title": "Screw the cameras on",
             "note": "Four screws each. The cable leaves on the side of the longer rung ends, on both cameras.\nThe screws cut their own thread. Stop as soon as the board sits still.",
             "moves": [{"add": "cameras", "on": "camera_plates", "from": FRONT}, {"add": "camera_screws", "on": "cameras", "from": FRONT, "by": "screw", "with": "screwdriver"}]},
            {"title": "Screw the brackets to the Pi",
             "note": "They go behind the board, across it, feet pointing away.\nFour screws, just tight.",
             "moves": [{"add": "pi_brackets", "on": "raspberry_pi", "from": "+y"}, {"add": "pi_screws", "on": "raspberry_pi", "from": FRONT, "by": "screw", "with": "screwdriver"}]},
            {"title": "Tie the Pi to the middle",
             "note": "Set the brackets on the two rods that carry the cameras, the Pi's power socket on the side the camera cables leave.\nThe bracket by the network socket goes right beside mark %d.\nA cable tie through each foot and round its rod. Pull both on that bracket tight.\nLeave the other two a click loose. The Pi grows as it warms up, and that bracket has to slide." % middle,
             "moves": [{"add": "raspberry_pi", "on": "long_rods", "from": FRONT}, {"add": "pi_ties", "on": "pi_brackets", "from": "+y"}]},
            {"title": "Run the cables to the Pi", "show": ["cable_left", "cable_right", "raspberry_pi", "cameras"],
             "note": "Keep the power off while you plug them in.\nFold each cable flat at 45°, just below its camera, so that it turns along the front of the bar.\nEach goes into the nearer of the Pi's two camera sockets, contacts towards the network socket.\nOne of them arrives the wrong way round. Give that one half a twist on the way, and hold both with a bit of tape."},
            {"title": "Stand it up and switch it on",
             "note": "Lay the stands on their sides and set the bar in from the front. Tape over the front rods keeps it there.\n%s\nCarry the bar by its thick rods. One fingertip can snap a thin one." % START,
             "moves": [{"add": "stands", "on": "long_rods", "from": "+y", "up": "+z"}]},
        ],
        "ownTools": {"stands_down": in_the_stands(b, "0", "1 - ease(t, 0.2, 0.6)", marked_rods(b)),
                     "stands_roll": in_the_stands(b, "120 * (1 - ease(t, 0.3, 0.7))", "ease(t, 0.05, 0.3) - ease(t, 0.7, 0.95)"),
                     "one_joint": one_joint(b)},
    }


def try_it(page):
    """The bar on a table outdoors, a car on the track in front of it, and what
    a phone shows of how far the car is."""
    b = page.bar
    # the error is close to z * sqrt((s z)^2 + c^2): matching and turning grow with the square, the scale with the range
    z = np.array([30.0, 200.0])
    e = b.error(z) / z
    slope = sqrt((e[1] ** 2 - e[0] ** 2) / (z[1] ** 2 - z[0] ** 2))
    scale = sqrt(max(0.0, e[0] ** 2 - (slope * z[0]) ** 2))
    focal = b.camera.f_px / 2                                             # px of the half-size picture, which is what the errors are stated in
    table = 750
    lens = [-page.glass(s) * [1, 1, -1] for s in ("right", "left")]                # the scene shows the design from behind
    sight = lambda p: {"tube": [numbers(p), [0, "far - 2.2 m", 900 - table]], "d": [3, 150], "color": "#ff5a1f", "finish": "glow"}
    return {
        "title": "Try it", "about": "How far is the car, and how sure is it?", "show": "world", "format": "3.140", "physics": 7, "result": "error",
        "floor": {"material": "meadow", "z": -table},
        "place": {"sky": "green_hills", "land": [{"material": "gravel", "decal": "tire_tracks", "path": [[0, 6000], [0, 400000]], "width": 3600}],
                  "scatter": [{"model": "farm_fence", "path": [[-3200, 12000], [-3200, 210000]]}, {"model": ["oak_tree", "slender_tree"], "count": 60, "beyond": 30000, "within": 300000},
                              {"model": "wildflowers", "count": 150, "within": 14000}]},
        "design": {"turn": [0, 0, 180]},
        "let": {"baseline": "cameras.xsize - %s mm" % mm(Module2.BOX[0]), "focal": round(focal), "blur": round(slope * focal * b.baseline, 3),
                "error": "far * sqrt((blur * far / (focal * baseline)) ^ 2 + %.5f ^ 2)" % scale,
                "digit": "10 ^ (floor(log10(error / 1 m)) - 1) * 1 m", "stated": "round(error / digit) * digit"},
        "props": {
            "table": {"model": "picnic_table", "at": [0, -160, -table]},
            "car": {"model": "car", "at": [0, "far", -table], "turn": [0, 0, 90]},
            "sight": {"at": [0, 0, 0], "shapes": [dict(sight(p), ghost=True) for p in lens]},
            "mug": {"model": "mug", "at": [250, -300, 0], "turn": [0, 0, 90]},
            "phone": {"model": "phone", "at": [250, -363, 38], "turn": [68, 0, 0], "size": [148, 72, 8], "grams": "180 g",
                      "shapes": [{"box": [140, 64, 1], "at": [0, 0, 8.2], "color": "#10151c", "ink": "#ffffff", "text": "{far as distance (m):0} ± {stated as distance (m)}"}]}},
        "camera": {"from": [0, 10], "at": [0, 0, 60], "span": 1150},
        "scenes": [{"title": "How far is it?", "seconds": 3, "expect": ["design stays upright", "phone on table and mug"],
                    "sliders": [{"name": "How far the car is", "id": "far", "range": ["10 m", "200 m"], "value": "60 m", "step": "5 m", "shownAs": "distance (m)", "on": "car"}],
                    "readouts": [{"name": "The phone shows", "text": "{far as distance (m):0} ± {stated as distance (m)}"}], "steps": []}],
    }
