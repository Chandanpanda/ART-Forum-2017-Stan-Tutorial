"""How to make the two-tube bar, step by step: what tubebar_cad.py puts beside
its 3D design.

Every length in the words is worked out from the bar.  Left and right are for
someone who stands behind it and looks the way the cameras do.
"""
from firstbar_guide import ALCOHOL, CAMERAS_FIRST, CARD, EPOXY, FILAMENT, PLUG_IN, POWER, START, mm, np, numbers

FRONT = "-y"


def build_it(page):
    """The page that says how to make it, as the design's own format has it."""
    b = page.bar
    (_, _), (_, half) = b.spans
    ends, middle = b.lenses["left"] - b.block / 2, b.length / 2 - half
    lines = [ends, middle, b.length - middle, b.length - ends]
    a = np.linspace(-1, 1, 9)
    ring = lambda x, s: numbers([page.at((x, s * b.apart / 2 + b.size[0] / 2 * np.sin(t), b.size[0] / 2 * np.cos(t))) for t in a])
    on_top = lambda x, s: numbers(page.at((x, s * b.apart / 2, b.size[0] / 2)))
    held = (ends, ends + b.block), (middle, b.length - middle), (b.length - ends - b.block, b.length - ends)
    dull = [[on_top(lo - 30, s), on_top(hi + 30, s)] for s in (1, -1) for lo, hi in held]
    glue = {"tool": "fine_brush", "does": "glue", "d": 5, "at": [on_top(x, s) for q in held for x in q for s in (1, -1)]}
    return {
        "title": "Build it", "about": "Print three blocks and glue two tubes into them", "show": "build", "format": "3.145",
        "flexible": ["cable_left", "cable_right"], "inputs": ["%s mm <= %s.tube_d <= %s mm" % (mm(b.size[0]), k, mm(b.size[0] + 0.6)) for k in ("camera_block", "middle_block")],
        "tools": ["1 m ruler or tape measure", "White or silver pen", "Small cross-head screwdriver", "Small brush", "3D printer"],
        "buy": [
            {"name": FILAMENT["name"], "parts": ["camera_block.part", "middle_block.part"], **FILAMENT},
            EPOXY,
            {"name": "Sandpaper, 240 grit", "note": "The kind that may get wet.", "count": 1},
            ALCOHOL,
            {"name": "Baking paper"},
            {"name": "Dust mask (N95), safety glasses, thin gloves"},
            CARD,
            POWER,
            {"name": "USB-C cable", "count": 1},
        ],
        "before": [CAMERAS_FIRST],
        "making": [
            {"parts": ["middle_block.part", "camera_block.part"], "steps": [
                {"title": "Print the middle block first", "do": "printer_3d",
                 "note": "Nothing needs supports.\nA tube should go through its rings by hand, with a little play for the glue.\nIf it sticks, set \"Tube's outside\" 0.2 mm larger in this design, in both kinds of block, and print it again.\nThen print the two camera blocks. They stand on end."}]}],
        "steps": [
            {"title": "Mark both tubes",
             "note": "Lay them side by side with their ends against a book.\nDraw a line round each at %s and %s mm from the left end, and at the same two places from the right end.\nA white or silver pen shows on black." % (mm(ends), mm(middle)),
             "moves": [{"add": "tubes[1]", "on": "tubes[0]", "from": "+y"}],
             "do": {"tool": "ruler", "along": [ring(x, s) for s in (1, -1) for x in lines], "d": 0.6}},
            {"title": "Sand where the blocks go",
             "note": "Wet the paper and rub both tubes dull, a hand's width at each end and round the middle. Glue does not hold on the shiny skin.\nRoughen the insides of the rings too.\nWipe all of it with alcohol.\nWear the mask and gloves: the dust is bad for lungs, and splinters go into fingers.",
             "do": [{"tool": "sandpaper", "along": dull}, {"tool": "rag", "does": "nothing", "along": dull}]},
            {"title": "Slide the blocks on, dry",
             "note": "The middle block first, then a camera block from each end.\nStand so that the small pillars of both camera blocks point away from you. The two narrow rings of the middle block are then on its left.\nThe outer faces of the camera blocks go on the outer lines, the wide part of the middle block between the two inner ones.\nOn a flat table all three have to stand on their feet by themselves.",
             "moves": [{"add": "middle_block", "on": "tubes", "from": "-x"}, {"add": "camera_blocks[0]", "on": "tubes", "from": "+x"}, {"add": "camera_blocks[1]", "on": "tubes", "from": "-x"}]},
            {"title": "Glue all three",
             "note": "Mix a few grams of slow epoxy.\nPush each block a hand's width aside, brush glue on both tubes where it belongs, and slide it back to its lines.\nThen turn both tubes round a few times. That spreads the glue in every ring at once.\nWipe off what comes out.",
             "do": glue},
            {"title": "Let it harden on its feet",
             "note": "Stand the bar on a flat table, on baking paper, and lay a book on each block.\nCheck the lines once more, and that both cameras' pillars look the same way.\nLeave it for a full day.",
             "do": "timer"},
            {"title": "Drop the tripod nut in",
             "note": "It goes into its pocket in the middle block from above. A drop of glue on one edge keeps it there.\nKeep the glue out of its thread.",
             "moves": [{"add": "tripod_nut", "on": "middle_block", "from": "+z"}]},
            {"title": PLUG_IN[0], "note": PLUG_IN[1],
             "moves": [{"add": "cable_left", "on": "camera_blocks[0]", "from": "+z"}, {"add": "cable_right", "on": "camera_blocks[1]", "from": "+z"}]},
            {"title": "Screw the cameras on",
             "note": "Four screws each, the cable's socket at the bottom, on the front of the pillars.\nThe screws cut their own thread. Stop as soon as the board sits still.",
             "moves": [{"add": "cameras", "on": "camera_blocks", "from": FRONT}, {"add": "camera_screws", "on": "cameras", "from": FRONT, "by": "screw", "with": "screwdriver"}]},
            {"title": "Screw the Pi on its posts",
             "note": "Stand behind the bar again, the cameras looking away from you.\nThe power socket goes on your side and the USB sockets to the right.\nFour screws, just tight.",
             "moves": [{"add": "raspberry_pi", "on": "middle_block", "from": "+z"}, {"add": "pi_screws", "on": "raspberry_pi", "from": "+z", "by": "screw", "with": "screwdriver"}]},
            {"title": "Run the cables to the Pi", "show": ["cable_left", "cable_right", "raspberry_pi", "cameras"],
             "note": "Keep the power off while you plug them in.\nEach cable lies flat on its camera's block. Fold it there at 45° so that it turns along the bar.\nIt goes into the nearer of the Pi's two camera sockets, contacts towards the network socket.\nOne of them arrives the wrong way round. Give that one half a twist on the way, and hold both down with a bit of tape."},
            {"title": "Switch it on",
             "note": "It stands on a table by itself, or on a tripod.\n%s\nCarry it by the tubes, not by a camera." % START},
        ],
    }
