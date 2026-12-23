"""The camera on paper: the error it is said to have, the bar under it, what
it weighs and costs, and what is on sale instead.

    python3 sim/scripts/stereo/check_design.py [-v]

   1  the error budget is what a pair of cameras with those faults would read
      wrong, tried 20,000 times over
   2  the bar turns the eyes by what a beam's own formulas say.  Must fail:
      a beam of half the depth
   3  the weight is the rods' volume, the parts can be cut from the rods that
      are paid for, and the camera's cables reach
   4  the push it takes is the push that buckles a chord (Euler).  Must
      fail: thinner chords, which the choice would otherwise drift to
   5  the recorded choice is the one the sweep makes today, and its numbers
      are today's
   6  no depth camera on the shop's list tells range as well at its own best.
      A whole view beyond 75 m is a lidar at ten times the price and three
      times the weight.  Must fail: that nobody does better
   7  a plain bar under the same two cameras bends as a frame of that beam
      does, is as warm in the sun as a wall cut into 360 pieces, and does what
      the README says.  None does as well as the truss for its weight.  Must
      fail: wood and plastic pipe, even for the first afternoon
"""
import sys
from dataclasses import replace

from common import Report, np
from spine import build, metrics
from stereo import bars, budget, chosen, design, parts

check = Report("check_design")
# g with the cameras on it, m at 100 m with a soft lens and with a sharp one, as sim/stereo/README.md has them
PLAIN = ((bars.WOUND[0], 99, 14.8, 14.7), (bars.PULTRUDED[0], 79, 5.7, 5.4), (bars.PULTRUDED[1], 191, 2.8, 2.2), (bars.PROFILE, 491, 4.4, 4.1), (bars.SQUARE_TUBE, 391, 3.1, 2.6),
         (bars.BATTEN, 297, 27.6, 27.6), (bars.PIPE, 280, 379, 379))


def tried(d, Z, n=20000, seed=0):
    """m, 1 sigma of the range read by a pair with the budget's faults."""
    rng = np.random.default_rng(seed)
    some = lambda sigma: rng.normal(0, sigma, n)
    f = d.camera.f_px * d.camera.sharp_W / d.camera.W
    turned = sum(some(v) for v in d.yaw(budget.HAND).values()) + some(parts.SYNC_S * budget.TURN_RAD_S)
    x = rng.uniform(-0.1, 0.1, n) * Z                  # near the middle: a turn moves the edge of a picture by more
    right = x - (d.baseline + some(budget.BASELINE_M))
    s, c = np.sin(turned), np.cos(turned)              # the right camera's own axes, turned about the vertical
    seen = (c * right + s * Z) / (c * Z - s * right)
    disparity = f * (x / Z - seen) + some(budget.MATCH_PX) + some(budget.CALIBRATION_FLOOR_PX)
    out = f * (1 + some(budget.FOCAL_REL)) * d.baseline / disparity - Z
    return 1.4826 * np.median(np.abs(out - np.median(out)))


def beam(d, duty):
    """The bar as a beam held in its middle: (rad, its weight; rad, the sun on
    one side; kg, the push fore or aft on one end that buckles a chord)."""
    m, half = d.model, d.length / 2e3
    chord = next(q for q in m.members if q.tag.startswith("chord"))
    E, A, side = chord.material.E, chord.section.A, d.side / 1e3
    EI = E * A * side ** 2 / 2                         # three chords at the corners of a triangle
    g = 9.81 * duty.manoeuvre_g
    per_m = m.structural_mass * g / (2 * half)
    tip = (d.head_g + d.nose.plate_g) * 1e-3 * g
    weight = 2 * (per_m * half ** 3 / 6 + tip * half ** 2 / 2) / EI
    sun = abs(chord.material.alpha) * duty.gradient_K * 2 * half / side
    # the one chord behind the other two takes the whole moment; it buckles between two joints
    bay = float(np.linalg.norm(m.nodes[chord.j] - m.nodes[chord.i]))
    euler = np.pi ** 2 * E * min(chord.section.Iy, chord.section.Iz) / bay ** 2
    arm = d.baseline / 2 - bay
    return weight, sun, euler * side * np.sqrt(3) / 2 / arm / 9.81


def in_the_sun(bar, n=360):
    """(K, K): Bar.sunny_side_K and Bar.lit_K of a hollow bar, its wall cut
    into n pieces.  Each takes the sun that falls on it and gives warmth to the
    air, to its two neighbours and, by its glow, to every piece it faces."""
    D, t = bar.across * 1e-3, bar.wall * 1e-3
    if bar.square:
        k, u = np.divmod((np.arange(n) + 0.5) * 4 / n, 1)
        out, u = np.stack([np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)], 1), u[:, None] - 0.5
        p, step = D * (out / 2 + u * out[:, ::-1] * [-1, 1]), 4 * D / n
    else:
        a = (np.arange(n) + 0.5) * 2 * np.pi / n
        out = np.stack([np.cos(a), np.sin(a)], 1)
        p, step = out * D / 2, np.pi * D / n
    to = p[None] - p[:, None]
    far = np.linalg.norm(to, axis=2) + np.eye(n)
    faces = -(to * out[:, None]).sum(2) * (to * out[None]).sum(2) / far ** 3                  # how much of what one gives off the other gets, but for a factor
    faces /= faces.sum(1, keepdims=True)
    along = bar.carries * t / step ** 2 * (2 * np.eye(n) - np.roll(np.eye(n), 1, 0) - np.roll(np.eye(n), -1, 0))
    T = np.linalg.solve(bars.AIR_W * np.eye(n) + bars.GLOW_W * (np.eye(n) - faces) + along, bar.takes * bars.SUN_W * np.maximum(out[:, 0], 0))
    return D * (T @ p[:, 0]) / (p[:, 0] @ p[:, 0]), T.mean()


def rods_needed(cuts, stock):
    """How many rods of `stock` mm the cuts take, longest first into the
    first rod with room (first-fit decreasing), 2 mm lost to every cut."""
    left = []
    for c in sorted(cuts, reverse=True):
        k = next((i for i, room in enumerate(left) if room >= c), None)
        if k is None:
            left.append(stock)
            k = len(left) - 1
        left[k] -= c + 2.0
    return len(left)


def main():
    d = chosen.CHOSEN
    got = [(Z, tried(d, Z), float(d.error(Z))) for Z in (30.0, 100.0, 200.0)]
    check("the budget is what such a pair reads wrong, within 5% (1)", all(abs(a / b - 1) < 0.05 for _, a, b in got),
          "; ".join("%.0f m: %.3f m tried, %.3f said" % q for q in got))

    weight, sun, push = beam(d, budget.HAND)
    yaw = d.yaw(budget.HAND)
    for name, by_hand in (("its own weight", weight), ("sun on one side", sun)):
        check("%s turns the eyes by what a beam's formula says, to a third (2)" % name, abs(yaw[name] / by_hand - 1) < 1 / 3,
              "%.0f urad, %.0f by the formula" % (yaw[name] * 1e6, by_hand * 1e6))
    full = metrics.evaluate(d.model, replace(budget.HAND, tip_mass_g=d.head_g), n_modes=6)
    same = [abs(np.degrees(yaw[a]) * 1e6 / full[b] - 1) for a, b in (("sun on one side", "yaw_grad_udeg"), ("a warmer day", "yaw_soak_udeg"))]
    check("and is what the truss's own suite reports (2)", max(same) < 1e-9, "%.1e apart" % max(same))
    check("must fail: a beam of half the depth (2)", not abs(yaw["its own weight"] / (4 * weight) - 1) < 1 / 3 and
          not abs(yaw["sun on one side"] / (2 * sun) - 1) < 1 / 3, "%.0f and %.0f urad" % (4e6 * weight, 2e6 * sun))

    volume = sum(np.pi / 4 * dia ** 2 * sum(cuts) for dia, cuts in d.rods.items())                        # mm3
    grams = volume * next(q for q in d.model.members).material.rho * 1e-6
    said = d.mass()["carbon rods"]
    check("the rods weigh their volume, to 5% (3)", abs(grams / said - 1) < 0.05, "%.1f g, %.1f said; %s" % (
        grams, said, ", ".join("%d of %.1f mm" % (len(c), dia) for dia, c in sorted(d.rods.items()))))
    for q in (d, chosen.SHORT, chosen.LONG_LENS, chosen.IN_STOCK):
        need = sum(int(np.ceil(rods_needed(c, parts.ROD_PACK_MM / 2) / 2)) * parts.ROD_PACK_INR[dia] for dia, c in q.rods.items())
        check("%s: the rods paid for are enough (3)" % q.label, need <= q.cost()["carbon rods"], "%d rupees needed, %d counted" % (need, q.cost()["carbon rods"]))
    longer = replace(d, length=d.length + 10.0)
    check("the cables reach, and would not reach 10 mm further (3)", d.cable_reaches and not longer.cable_reaches, "%.0f mm to each camera" % (d.baseline * 500))

    look, up = d.axes["fore and aft"], d.axes["up and down"]
    chords = {q.i for q in d.model.members if q.tag.startswith("chord")}
    depth = np.unique([(d.model.nodes[k] @ look).round(6) for k in chords], return_counts=True)[1]
    check("two chords are in front, one is behind, and up is up (4)", len(depth) == 2 and depth[1] == 2 * depth[0] and up[2] > 0.8)
    fore = d.push_kg["fore and aft"]
    check("the push it takes is the one that buckles a chord, to a third (4)", abs(fore / push - 1) < 1 / 3 and fore >= design.PUSH_KG,
          "%.1f kg, %.1f by Euler's formula" % (fore, push))
    thin = replace(d, d_chord=1.5)
    check("must fail: 1.5 mm chords (4)", min(thin.push_kg.values()) < design.PUSH_KG, "%.1f kg" % min(thin.push_kg.values()))

    now = design.choose(design.grid(parts.MODULE_2, design.longest(parts.MODULE_2)))
    check("the sweep still chooses it (5)", now == d, now.label)
    for q, g, inr, soft, sharp in chosen.RECORD:
        is_ = sum(q.mass().values()), sum(q.cost().values()), float(q.error(100.0)), float(q.error(100.0, sharp=True))
        check("%s: as recorded (5)" % q.label, abs(is_[0] - g) < 0.6 and abs(is_[1] - inr) < 1 and abs(is_[2] - soft) < 0.006 and abs(is_[3] - sharp) < 0.006,
              "%.1f g, %.0f rupees, %.3f and %.3f m" % is_)

    ours = lambda Z: float(d.error(Z)) / Z
    shop = [r for r in parts.RIVALS if r.rel and r.inr]
    check("each depth camera on the shop's list, at the furthest it is rated: ours is five times better or more (6)",
          len(shop) >= 2 and all(r.rel > 5 * ours(r.reach_m) for r in shop),
          "; ".join("%s %.0f%% at %.0f m, ours %.1f%%" % (r.name, 100 * r.rel, r.reach_m, 100 * ours(r.reach_m)) for r in shop))
    check("and lighter and cheaper with its computer than they are without (6)", all(
        sum(d.mass(True).values()) < r.mass_g and sum(d.cost(computer="4 GB").values()) < r.inr / 4 for r in shop),
        "%.0f g and %.0f rupees of parts" % (sum(d.mass(True).values()), sum(d.cost(computer="4 GB").values())))
    far = min((r for r in parts.RIVALS if r.inr and not r.one_spot and r.reach_m > 75), key=lambda r: r.inr)
    whole = sum(d.cost(computer="4 GB").values()), sum(d.mass(True).values())
    check("the cheapest whole view beyond 75 m costs ten times as much and weighs three times (6)", far.inr > 10 * whole[0] and far.mass_g > 3 * whole[1],
          "%s: %d rupees, %.0f g, %s" % (far.name, far.inr, far.mass_g, far.claim))
    best = [r for r in parts.RIVALS if r.rel and not r.inr]
    check("must fail: that nobody does better (6)", all(r.rel < ours(r.reach_m) and r.mass_g > 50 * sum(d.mass().values()) for r in best),
          "; ".join("%s: %s, %.1f kg" % (r.name, r.claim, r.mass_g / 1e3) for r in best))

    apart = lambda a, b: max(abs(p / q - 1) for p, q in zip(a, b))
    round_ones, hollow = [*bars.WOUND, *bars.PULTRUDED, bars.PIPE], [*bars.WOUND, *bars.PULTRUDED, bars.PIPE, bars.PROFILE, bars.SQUARE_TUBE]
    off = {}
    for b in round_ones:
        m = build.tube(d.baseline * 1e3, b.across, b.wall, b.stuff, d.head_g + d.nose.plate_g)
        got, said = budget.bar_yaw(m, replace(budget.HAND, gradient_K=b.sunny_side_K)), b.yaw(d)
        off[b.name] = apart([got[k] for k in ("its own weight", "sun on one side")], [said[k] for k in ("its own weight", "sun on one side")])
    check("a plain bar bends as a frame of that beam does, to 1% (7)", max(off.values()) < 0.01, "%.2f%% at worst, of %d" % (100 * max(off.values()), len(off)))
    off = {b.name: apart(in_the_sun(b), (b.sunny_side_K, b.lit_K)) for b in hollow}
    check("and its sunny side is as warm as that of a wall cut into 360 pieces, to 1% (7)", max(off.values()) < 0.01, "%.2f%% at worst, of %d" % (100 * max(off.values()), len(off)))
    for b, g, soft, sharp in PLAIN:
        is_ = b.grams(d), b.reading(d).error(100.0), b.reading(d, sharp=True).error(100.0)
        check("%s: as the README has it (7)" % b.name, abs(is_[0] - g) < 0.6 and all(abs(a - w) < max(0.06, 0.01 * w) for a, w in zip(is_[1:], (soft, sharp))), "%.1f g, %.2f and %.2f m" % is_)
    worth = lambda g, m: (g + parts.PI5_G) * m
    price = {b.name: worth(b.grams(d), b.reading(d).error(100.0)) for b, *_ in PLAIN}
    ours = worth(sum(d.mass().values()), float(d.error(100.0)))
    check("none does as well as the truss for its weight, by far (7)", min(price.values()) > 2 * ours, "%.0f m g; the best, %s, %.0f" % (ours, min(price, key=price.get), min(price.values())))
    # its own weight moves nothing while it is held the same way up
    left = budget.CALIBRATION_FLOOR_PX * d.camera.W / d.camera.sharp_W / d.camera.f_px
    sun = {b.name: b.yaw(d)["sun on one side"] / left for b in (bars.PROFILE, bars.BATTEN, bars.PIPE)}
    check("held the same way up, the aluminium profile moves less in the sun than the walk leaves (7)", sun[bars.PROFILE.name] < 1, "%.2f of it" % sun[bars.PROFILE.name])
    check("must fail: a wooden batten and a plastic pipe, even for the first afternoon (7)", min(sun[bars.BATTEN.name], sun[bars.PIPE.name]) > 10, "%.0f and %.0f times what the walk leaves" % (
        sun[bars.BATTEN.name], sun[bars.PIPE.name]))
    return check.done()


if __name__ == "__main__":
    sys.exit(main())
