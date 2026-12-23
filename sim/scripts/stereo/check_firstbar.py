"""The first bar, as one person glues it at a table: does it go together, does
it hold still, and does it hold.

    python3 sim/scripts/stereo/check_firstbar.py [-v]

   1  every thin rod touches the two long ones it is tied to and clears all the
      others; no two ties are in each other's way.  Must fail: diagonals that
      cross the long rod right at its mark
   2  it turns the eyes by what a beam's own formulas say, and by less than the
      walk leaves anyway, whatever the glue and the plastic turn out to be and
      with its rods laid wrong.  Must fail: cameras on thin rods, and a
      computer that is glued on
   3  it takes the push it is asked to, by the shear a triangle's faces carry
      and Euler's formula.  Must fail: two bays fewer
   4  the cut list is the bar, and comes out of the rods it says to buy.  The
      cables reach, one of them with half a twist.  Must fail: a longer bar
   5  the printed parts fit the rods, the cameras and the Pi, stand in no
      camera's view, and print without supports
   6  the stands hold the bar whichever face is up, touch nothing but the long
      rods and let it out upwards; the finished bar stands in them on its side,
      with its power plugged in.  Must fail: stands at the marks instead of
      between them
   7  the 3D design that firstbar_cad.py writes is this bar: its rods are the
      cut list, and every part of it has one place
"""
import re
import sys
from collections import Counter
from dataclasses import replace
from itertools import combinations

from common import Report, np
from firstbar_cad import Page
from stereo import budget, firstbar as fb, parts
from stereo.design import PUSH_KG
from truss.geometry import capsule_gap
from truss.spec import Module2, Stock

check = Report("check_firstbar")
WITH_MM = 0.05                       # two rods closer than this touch


def along(r, step=1.0):
    """Points down the middle of a rod, end to end."""
    n = max(2, int(np.ceil(r.cut / step)) + 1)
    return r.p0 + np.linspace(0, 1, n)[:, None] * (r.p1 - r.p0)


def gaps(laid):
    """(furthest from touching of the pairs that are tied, mm; nearest of all
    the others)"""
    tied, others = [], []
    for a, b in combinations(laid, 2):
        if a.kind == b.kind == "chord":
            continue
        g = float(capsule_gap(b.p0, b.p1, b.d / 2, a.p0[None], a.p1[None], np.array([a.d / 2]), step=0.5)[0])
        (tied if a.kind == "chord" and a.a[0] in (b.a[0], b.b[0]) else others).append(g)
    return max(np.abs(tied)), min(others)


def beam(bar, duty):
    """rad: (its weight, the sun on one side) as a beam held in its middle."""
    half, side = bar.baseline / 2, bar.side / 1e3
    E, A, g = Stock.E * 1e6, Stock.area(bar.d_chord) * 1e-6, 9.81 * duty.manoeuvre_g
    EI = E * A * side ** 2 / 2
    carbon = bar.mass()["carbon rods"] * 1e-3
    rungs = sum(Stock.rho_lin(r.d) * r.cut for r in bar.of_kind("rung")) * 1e-6
    tip = (bar.head_g + bar.plate_g) * 1e-3 + rungs / 2
    weight = 2 * g * ((carbon - rungs) / (bar.length / 1e3) * half ** 3 / 6 + tip * half ** 2 / 2) / EI
    return weight, abs(fb.material.CARBON_UD.alpha) * duty.gradient_K * 2 * half / side


def by_shear(bar):
    """kg up or down on one camera at which a diagonal of the front face
    buckles.  The three faces share the push as they would in a thin tube, the
    front one two thirds; the camera stands in front of the bar's middle and
    twists it, which the faces carry round in a ring."""
    m = bar.model
    ahead = m.nodes[m.faces["right"][0]][1] * 1e3
    a = bar.lean(bar.pitch - 2 * bar.beside)
    share = (2 / 3 + ahead * bar.side / (2 * sqrt3 / 4 * bar.side ** 2)) / np.sin(a)
    euler = np.pi ** 2 * Stock.E * Stock.I_rod(bar.d_diag) / (bar.side / np.sin(a)) ** 2
    return euler / share / 9.81


sqrt3 = np.sqrt(3.0)


def moved_px(bar, m):
    """px at long range by which bar `m` moves the cameras, all causes."""
    f = bar.camera.f_px * bar.camera.sharp_W / bar.camera.W
    every = {**budget.bar_yaw(m, budget.HAND), **bar.warmth(m)}
    return f * float(np.sqrt(sum(v ** 2 for v in every.values())))


def rods_needed(cuts, stock):
    """First-fit decreasing, 2 mm lost to every cut."""
    left = []
    for c in sorted(cuts, reverse=True):
        k = next((i for i, room in enumerate(left) if room >= c), None)
        if k is None:
            left.append(stock)
            k = len(left) - 1
        left[k] -= c + 2.0
    return len(left)


def to_rod(P, r):
    """mm from each of the points P to the surface of a rod"""
    d = r.p1 - r.p0
    t = np.clip((P - r.p0) @ d / (d @ d), 0, 1)
    return np.linalg.norm(P - r.p0 - t[:, None] * d, axis=1) - r.d / 2


def stuff(part, at, step=1.0):
    """Points all through a printed part, where it stands on the bar."""
    got, _ = part.filled(step)
    lo, hi = part.extent
    ax = [a + (np.arange(k) + 0.5) * (b - a) / k for a, b, k in zip(lo, hi, got.shape)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), -1)[got] + at


def block(lo, hi, step=1.0):
    """Points all through a box, its faces and corners among them."""
    ax = [np.linspace(a, b, max(2, int(np.ceil((b - a) / step)) + 1)) for a, b in zip(lo, hi)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)


def flat_cable(bar, side, step=2.0):
    """Points all over a camera's cable on its way."""
    p, out = bar.ribbon(side), []
    for a, b in zip(p, p[1:]):
        across = np.array([1.0, 0, 0]) if abs(b[2] - a[2]) > 1 else np.array([0, 0, 1.0])
        t = np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step) + 1))[:, None, None]
        out.append((a + t * (b - a) + np.linspace(-0.5, 0.5, 9)[None, :, None] * fb.RIBBON_W * across).reshape(-1, 3))
    return np.concatenate(out)


def main():
    bar = fb.first()
    f = bar.camera.f_px * bar.camera.sharp_W / bar.camera.W

    # ------------------------------------------------------------------ 1
    touch, clear = gaps(bar.rods_laid)
    check("every rod touches the two it is tied to and stays off all the others (1)", touch < WITH_MM and clear > bar.d_diag / 2,
          "%.3f mm from touching at worst, %.2f mm from another, taking its ends for round" % (touch, clear))
    crossed = tuple(r if r.kind == "chord" else bar._lap(r.kind, r.face, *((c, bar.stations[np.abs(bar.stations - x).argmin()] if r.kind == "web" else x)
                    for c, x in (r.a, r.b)), r.d) for r in bar.rods_laid)
    check("must fail: diagonals that cross right at the marks (1)", gaps(crossed)[1] < 0, "%.2f mm" % gaps(crossed)[1])
    room = min(b[1] - a[2] for a, b in zip(bar.ties, bar.ties[1:]) if a[0] == b[0])
    check("no two ties are in each other's way (1)", room > fb.LUMP_MM, "%.1f mm between two of %d" % (room, len(bar.ties)))

    # ------------------------------------------------------------------ 2
    yaw, by_hand = bar.yaw(), beam(bar, budget.HAND)
    for name, want in zip(("its own weight", "sun on one side"), by_hand):
        check("%s turns the eyes by what a beam's formula says, to a third (2)" % name, abs(yaw[name] / want - 1) < 1 / 3,
              "%.1f urad, %.1f by the formula" % (yaw[name] * 1e6, want * 1e6))
    px = moved_px(bar, bar.model)
    check("all of it together is less than half of what the walk leaves (2)", px < budget.CALIBRATION_FLOOR_PX / 2,
          "%.3f px of %.2f: %s" % (px, budget.CALIBRATION_FLOOR_PX, ", ".join("%s %.3f" % (k, v * f) for k, v in yaw.items())))
    got = {}
    for name, what in (("glue three times as soft", dict(epoxy=replace(fb.EPOXY, E=1e9, G=0.4e9))), ("three times as stiff", dict(epoxy=replace(fb.EPOXY, E=9e9, G=3.3e9))),
                       ("plastic half as stiff", dict(petg=replace(fb.PETG, E=1e9, G=0.35e9))), ("twice as stiff", dict(petg=replace(fb.PETG, E=4e9, G=1.4e9))),
                       ("growing half as much again", dict(petg=replace(fb.PETG, alpha=90e-6)))):
        got[name] = moved_px(bar, bar.framed(**what))
    check("and stays so whatever the glue and the plastic turn out to be (2)", max(got.values()) < budget.CALIBRATION_FLOOR_PX / 2,
          ", ".join("%s %.3f" % q for q in got.items()))
    wrong = [bar.framed(bar.slipped(np.random.default_rng(k))) for k in range(8)]
    off = [moved_px(bar, m) for m in wrong]
    check("and with its thin rods laid up to %.0f mm wrong it is still under what the walk leaves (2)" % (2 * fb.SLIP_MM), max(off) < budget.CALIBRATION_FLOOR_PX,
          "%.3f typical, %.3f worst of %d" % (np.median(off), max(off), len(off)))
    thin, now = replace(bar, d_rung=bar.d_diag), bar.warmth()
    check("must fail: the cameras on thin rods (2)", thin.warmth()["warm cameras"] > 5 * now["warm cameras"],
          "%.3f px for warm cameras instead of %.3f" % (thin.warmth()["warm cameras"] * f, now["warm cameras"] * f))
    glued = bar.warmth(bar.framed(glued=True))
    check("must fail: the computer glued on at both brackets (2)", glued["warm computer"] > 3 * now["warm computer"] and glued["warm computer"] * f > px,
          "%.3f px for a warm computer instead of %.3f" % (glued["warm computer"] * f, now["warm computer"] * f))

    # ------------------------------------------------------------------ 3
    push, want = bar.breaks_at(), by_shear(bar)
    check("it takes %.0f kg on one camera from any side (3)" % PUSH_KG, min(bar.push_kg.values()) >= PUSH_KG,
          "; ".join("%s %.1f kg, then %s" % (k, *v) for k, v in push.items()))
    check("up and down it is what the shear in the faces and Euler's formula say, to a third (3)", abs(push["up and down"][0] / want - 1) < 1 / 3,
          "%.2f kg, %.2f by the formula" % (push["up and down"][0], want))
    weak = min(min(bar.breaks_at(m).values())[0] for m in wrong)
    check("and with the rods laid wrong it takes nine tenths of that (3)", weak > 0.9 * PUSH_KG, "%.2f kg" % weak)
    n = bar.bays - 2
    fewer = replace(bar, bays=n, alpha=float(np.degrees(np.arctan2(bar.side, (bar.lenses["right"] - bar.lenses["left"]) / n))))
    check("must fail: two bays fewer (3)", min(fewer.push_kg.values()) < PUSH_KG, "%.2f kg" % min(fewer.push_kg.values()))

    # ------------------------------------------------------------------ 4
    cut = bar.cut_list()
    made = sorted(r.cut for r in bar.rods_laid)
    listed = sorted(mm for _, mm, n, _ in cut for _ in range(n))
    check("the cut list is the rods of the bar, to the millimetre (4)", len(made) == len(listed) and all(-0.01 < b - a < 1 for a, b in zip(made, listed)),
          ", ".join("%d of %d mm" % (n, mm) for _, mm, n, _ in cut))
    buy = bar.rods_to_buy()
    need = {d: rods_needed([mm for q, mm, n, _ in cut if q == d for _ in range(n)], parts.ROD_PACK_MM / 2) for d in buy}
    check("and comes out of the rods it says to buy, 2 mm lost to a cut (4)", need == buy, "%s, %s" % (need, buy))
    paid = sum(parts.ROD_PACK_INR[d] * int(np.ceil(n / 2)) for d, n in buy.items())
    check("which are paid for (4)", paid <= bar.cost()["carbon rods"], "%d rupees, %d counted" % (paid, bar.cost()["carbon rods"]))
    longer = replace(bar, length=bar.length + bar.bays * 3.0)
    slack = [min(b.slack("left"), b.slack("right")) for b in (bar, longer)]
    check("the cables reach with slack to spare (4)", slack[0] >= fb.RIBBON_SPARE_MM, "%.0f and %.0f mm over" % (bar.slack("left"), bar.slack("right")))
    check("must fail: a bar %.0f mm longer (4)" % (longer.length - bar.length), slack[1] < fb.RIBBON_SPARE_MM, "%.0f mm over" % slack[1])
    twist = {side: bar.half_twist(side) for side in bar.lenses if bar.arrives(side) < 0}
    check("just one of them arrives at its camera the wrong way round, and has the length for half a twist (4)",
          len(twist) == 1 and all(bar.slack(side) - mm >= fb.RIBBON_SPARE_MM for side, mm in twist.items()), ", ".join("the %s one, %.1f mm" % q for q in twist.items()))

    # ------------------------------------------------------------------ 5
    front = bar.at["top"][0]
    on_rungs = {k: np.array([x, front + (bar.d_chord + bar.d_rung) / 2, 0.0]) for k, x in bar.lenses.items()}
    on_chords = [np.array([x, front, 0.0]) for x in bar.columns]
    for part, places, kind in ((bar.plate, on_rungs.values(), "rung"), (bar.bracket, on_chords, "chord")):
        holds, clears = [], []
        for at in places:
            for r in bar.rods_laid:
                (holds if r.kind == kind else clears).append(float((part.distance(along(r, 0.5) - at) - r.d / 2).min()))
        seated = [d for d in holds if d < 1.0]
        check("each %s takes its two %ss into its grooves with room for glue and stays off every other rod (5)" % (part.name, kind),
              len(seated) == 4 and all(0.05 < d < 0.2 for d in seated) and min(clears) > 0.9, "%s; %.1f mm from the next" % (["%.2f" % d for d in seated], min(clears)))
    # a screw through every hole of the board and of the Pi finds plastic all round a hole to cut its thread in
    into = [(bar.plate, [(x, bar.board_y - 2.0, Module2.LENS_UP - z) for x, z in Module2.holes()])]
    into += [(bar.bracket, [q - at for q in (bar.on_pi(*h, -fb.PI_T - 2.0) for h in fb.PI_HOLES) if abs(q[0] - at[0]) < 1]) for at in on_chords]
    a = np.arange(8) * np.pi / 4
    ring = np.stack([np.cos(a), 0 * a, np.sin(a)], 1) * (fb.PILOT_D / 2 + 0.3)
    found = [part.distance(np.array(q))[0] > fb.PILOT_D / 2 - 0.1 and (part.distance(np.array(q) + ring) < 0).all() for part, at in into for q in at]
    check("every hole of the camera's board and of the Pi has a screw hole behind it (5)", len(found) == 8 and all(found), "%d of %d" % (sum(found), len(found)))
    wide, up, deep = fb.CAMERA_SOCKET
    socket = block((-wide / 2, bar.board_y - deep, bar.board_z[0]), (wide / 2, bar.board_y, bar.board_z[0] + up))
    room = float(bar.plate.distance(socket).min())
    check("the plate leaves the camera's cable socket free (5)", room > 0.5, "%.1f mm" % room)
    (hi, y0, lo), holes = bar.on_pi(0, 0), [bar.on_pi(*q) for q in fb.PI_HOLES]
    pi = block((hi - fb.PI_BOARD[0], y0 - fb.PI_T - fb.PI_UNDER, lo), (hi, y0 + fb.PI_TALLEST, lo + fb.PI_BOARD[1]), 2.0)
    under = pi[pi[:, 1] < y0 - fb.PI_T]
    bare = np.min([np.hypot(under[:, 0] - h[0], under[:, 2] - h[2]) for h in holes], 0) > fb.PI_PAD / 2 + 0.75
    room = min(min(float(to_rod(pi, r).min()) for r in bar.rods_laid), min(float(bar.bracket.distance(under[bare] - at).min()) for at in on_chords))
    check("the Pi and what it has underneath touch nothing but the studs (5)", room > 0.3, "%.1f mm" % room)
    cables = {k: flat_cable(bar, k) for k in bar.lenses}
    room = min(float(to_rod(q, r).min()) for q in cables.values() for r in bar.rods_laid)
    room = min([room] + [float(part.distance(q - at).min()) for q in cables.values() for part, at in [(bar.plate, p) for p in on_rungs.values()] + [(bar.bracket, p) for p in on_chords]])
    check("the cables run clear of the rods and the printed parts (5)", room > 0.5, "%.1f mm" % room)
    everything = np.concatenate([along(r) for r in bar.rods_laid] + [stuff(bar.plate, p) for p in on_rungs.values()] + [stuff(bar.bracket, p) for p in on_chords] + [pi, *cables.values()])
    inside = 0
    for at in on_rungs.values():
        # from the lens's foot on the board, which is behind the glass, and 3 degrees wider than it sees
        d = everything - at - [0, bar.board_y + Module2.PCB_T, 0]
        w, h = (np.tan(np.radians(v / 2 + 3.0)) for v in Module2.FOV)
        inside += int(((d[:, 1] > 0.5) & (np.abs(d[:, 0]) < w * d[:, 1]) & (np.abs(d[:, 2]) < h * d[:, 1])).sum())
    check("nothing of it is in a camera's picture (5)", inside == 0, "%d of %d points" % (inside, len(everything)))
    for q in (bar.plate, bar.bracket, bar.stand):
        check("the %s prints without supports (5)" % q.name, q.overhang() < 1.0, "%.1f mm at most past what holds it" % q.overhang())

    # ------------------------------------------------------------------ 6
    def held(xs, lifts=(0.0, *np.arange(0.5, 6, 0.5), *np.arange(6, 100, 4.0))):
        """(mm the long rods can shake in the stands, mm to the nearest other
        rod), whichever face is up and while the bar is lifted out"""
        chords, others = [], np.inf
        for face in bar.FACES:
            for x in xs:
                for r in bar.rods_laid:
                    P = bar.in_stand(along(r, 0.5), face) - [x, 0, 0]
                    P = P[np.abs(P[:, 0]) < bar.STAND_THICK / 2 + 5]
                    if len(P):
                        d = [float(bar.stand.distance(P + [0, 0, h]).min()) - r.d / 2 for h in lifts]
                        if r.kind == "chord":
                            chords.append((d[0], min(d)))
                        else:
                            others = min(others, min(d))
        return max(c[0] for c in chords), min(c[1] for c in chords), others

    xs = bar.stand_at()
    loose, tight, others = held(xs)
    check("the stands hold all three long rods with any face up, touch nothing else, and let the bar out upwards (6)", 0 < tight and loose < 0.3 and others > fb.LUMP_MM,
          "%d stands; %.2f mm of play, %.1f mm to the next rod" % (len(xs), loose, others))
    check("must fail: stands at the marks (6)", held(bar.stations[[0, 4, 8, 12]], (0.0,))[2] < 0, "%.1f mm" % held(bar.stations[[0, 4, 8, 12]], (0.0,))[2])
    apart = min(abs(x - (a + b) / 2) - (b - a) / 2 for x in xs for _, a, b, _ in bar.ties) - bar.STAND_THICK / 2
    check("and leave room to tie beside them (6)", apart > 10, "%.0f mm" % apart)
    plates = np.concatenate([stuff(bar.plate, p) for p in on_rungs.values()])
    table = min([float((bar.in_stand(np.array([r.p0, r.p1]), face)[:, 2] - r.d / 2).min()) for face in bar.FACES for r in bar.rods_laid]
                + [float(bar.in_stand(plates, face)[:, 2].min()) for face in bar.FACES if face != "front"])
    check("nothing of the bar reaches the table (6)", table > 5, "%.1f mm" % table)
    # on its side: up from the table is now along the stand's y, and the depth of its foot is its z
    lumps = [(r.cut * Stock.rho_lin(r.d) / 1e3, (r.p0 + r.p1) / 2) for r in bar.rods_laid]
    lumps += [(bar.plate_g + bar.head_g, p + [0, bar.board_y, 0]) for p in on_rungs.values()]
    lumps += [(bar.bracket.volume * fb.PETG_G_MM3, p + [0, bar.bracket_y, 0]) for p in on_chords] + [(parts.PI5_G, bar.on_pi(*np.array(fb.PI_BOARD) / 2))]
    g, at = np.array([q[0] for q in lumps]), bar.in_stand(np.array([q[1] for q in lumps]))
    empty, own = bar.stand.volume * fb.PETG_G_MM3 / 3, stuff(bar.stand, np.zeros(3))[:, 2].mean()          # printed mostly hollow, a third of solid
    deep = bar.stand.extent[:, 2]
    middle = (g @ at[:, 2] + len(xs) * empty * own) / (g.sum() + len(xs) * empty)
    check("with its cameras looking level it stands by itself, in the stands laid on their sides (6)", deep[0] + 10 < middle < deep[1] - 10,
          "its weight stands %.0f mm in from the front edge of a foot %.0f mm deep" % (deep[1] - middle, np.ptp(deep)))
    under = bar.on_pi(0, 0)[2] + np.abs(bar.stand.extent[:, 1]).max()
    check("and leaves room below the Pi for a power plug with a bend in it (6)", under > fb.PLUG_MM + fb.LUMP_MM, "%.0f mm" % under)

    # ------------------------------------------------------ 7. the 3D design
    files = Page(bar).all()
    whole, drawn, placed = files["main.asm.txt"], Counter(), Counter()
    for name, file, n in re.findall(r'use (\w+) = part\("(\w+\.part)"(?:, copies: (\d+))?\)', whole):
        placed.update({name + ("[%d]" % k if n else ""): 1 for k in range(int(n or 1))})
        size = re.search(r"param d: length = ([\d.]+).*\n.*param length: length = ([\d.]+)", files[file + ".txt"])
        if size:
            drawn[tuple(map(float, size.groups()))] += int(n or 1)
    check("the 3D design's rods are the cut list (7)", drawn == {(d, mm): n for d, mm, n, _ in bar.cut_list()}, "%d rods" % sum(drawn.values()))
    joints = Counter(b for b in re.findall(r"joint \w+ = fixed\([^,]+, (\w+(?:\[\d+\])?)\.\w+, same_way", whole))
    check("and every part of it has one place (7)", joints == placed, "%d parts" % len(placed))
    return check.done()


if __name__ == "__main__":
    sys.exit(main())
