"""The solver, on points whose every pixel is known: a camera calibrated on
a chessboard and moved since, a walk of a few metres, noise, and a third of
the points on a vehicle.

    python3 sim/scripts/stereo/check_bundle.py [-v]

   1  its derivatives are the derivatives
   2  a few metres of walking brings the far range back to within half of
      what every range is quoted with, and the error left is the size it says,
      within a factor of two and a half either way.  Nothing on the vehicle is
      taken for ground
   3  one pair alone leaves yaw open, and says so.  Must fail: a solver told
      its lenses are perfect is sure of a yaw that is wrong
   4  one known distance closes it
   5  a turn carries every point across the lens, and is solved as well as a
      straight walk even when the bench left k3 out, as many do.  Must fail:
      the same with k2 and k3 held where the bench put them
   6  points all beyond a hundred metres do as well, with a third of them
      creeping along, of which one in a hundred at most is taken for still.
      Must fail: judging that from pair to pair only, which lets several
      times more through.  A scene all at ONE range says nothing, and it says
      so
   7  a chain that breaks is solved over its longest run, with a note
   8  a scene with no majority is refused.  A vehicle that IS the majority
      calibrates as well as the ground does: any one rigid thing will do
   9  pictures read out line by line while the camera turns and travels are
      solved to a tenth of a pixel, and as well as if it had stood still.
      Must fail: the same, with the solver told that the shutter does not
      roll.  (Everything else here is with a shutter that does not, to try
      one thing at a time)
  10  under a cloudy sky two corners in three are on clouds, drifting
      together.  They are not taken for the ground.  Must fail: one vote each
"""
import sys

from dataclasses import replace

from common import H, Report, W, benched, np, parallel
from stereo import bundle as bd, drift, rig as rigs

check = Report("check_bundle")
RIGS = 8
NOISE = 0.2                                            # px, every reading
HALF = bd.CALIBRATION_FLOOR_PX / 2                     # what a walk may leave: the other half is for pictures, which this has none of
COLUMNS = np.array([-0.45, -0.2, 0.0, 0.2, 0.45])      # where in the picture the far error is read, x / z


def far_error(truth, belief, Z=100.0):
    """px at range Z across the picture."""
    P = np.stack([COLUMNS * Z, 0 * COLUMNS, np.full(5, Z)], 1)
    return rigs.misread(truth, belief, P)[0]


def walk(truth, rng, frames=5, n=500, near=5.0, far=300.0, turn=0.03, movers=(0.35,), way=(0.03, 0.005, 0.9), swing=None, clouds=0.0):
    """(Tracks, which body each point is on, their true places).  frames
    `way` m apart; `turn` rad, how much the walk turns altogether; movers: the
    share of the points on each vehicle, every one going its own way; swing
    (frames, 6): the turn and travel during each readout, rad and m; clouds:
    the share of the points on clouds, a kilometre off and up, in a wind."""
    P = np.stack([rng.uniform(-0.55, 0.55, n), rng.uniform(-0.40, 0.40, n),
                  1 / np.exp(rng.uniform(np.log(near), np.log(far), n))], 1)
    s = np.linspace(0, 1, frames)[:, None]
    R = bd.expm(s * np.array([0.2, 1.0, 0.1]) * turn)
    t = -s * np.array(way) * (frames - 1)
    body = np.searchsorted(np.cumsum(movers), rng.random(n)) if len(movers) else np.zeros(n, int)
    body = np.where(body == len(movers), 0, body + 1)
    speed = np.concatenate([np.zeros((1, 3)), rng.normal(0, 0.5, (len(movers), 3)) + [0.3, 0, 0.6], [[14.0, 0.0, 6.0]]])
    sky = rng.random(n) < clouds
    P[sky, 1:] = np.stack([rng.uniform(-0.4, -0.05, n), np.full(n, 1e-3)], 1)[sky]
    body[sky] = len(movers) + 1
    X = np.stack([P[:, 0], P[:, 1], np.ones(n)], 1) / P[:, 2:]
    obs = np.full((n, frames, 4), np.nan)
    for k in range(frames):
        Xk = X + speed[body] * k
        Pk = np.stack([Xk[:, 0] / Xk[:, 2], Xk[:, 1] / Xk[:, 2], 1 / Xk[:, 2]], 1)
        o, z = bd.predict(truth, R[k:k + 1], t[k:k + 1], Pk)
        for _ in range(0 if swing is None else 3):               # which line it is on depends on where it lands
            o, z = bd.predict(truth, R[k:k + 1], t[k:k + 1], Pk, swing=swing[k:k + 1], when=bd.lines(truth, o))
        o = o[:, 0] + rng.normal(0, NOISE, (n, 4))
        ok = (z[:, 0] > 0.5) & (o > 5).all(1) & (o < np.array([W, H, W, H]) - 5).all(1)
        obs[ok, k] = o[ok]
    return bd.Tracks(obs, np.full(obs.shape, NOISE)), body, P


def without_k3(rig):
    """The rig as a bench that fits k1 and k2 alone would leave it: the best
    such lenses, a tenth of a pixel or so out, and allowed to be."""
    r = np.linspace(0.02, 0.72, 60)

    def fit(l):
        A = np.stack([r, r ** 3, r ** 5], 1) * r[:, None]                  # weighted by the area at each radius
        s, a, b = np.linalg.lstsq(A, (r + l.k1 * r ** 3 + l.k2 * r ** 5 + l.k3 * r ** 7) * r, rcond=None)[0]
        return replace(l, fx=l.fx * s, fy=l.fy * s, k1=a / s, k2=b / s, k3=0.0)

    sigma = rig.bench_sigma.copy()
    for q in (rigs.I_L, rigs.I_R):
        sigma[q.start + 2:q.start + 6] = 3e-3, 0.05, 0.2, 0.2
    return replace(rig, bench_left=fit(rig.bench_left), bench_right=fit(rig.bench_right), bench_sigma=sigma)


def held(prior, *names):
    """The prior with those parameters held where the bench put them."""
    keep = np.array([k.rstrip("LR") not in names for k in rigs.NAMES], float)
    return bd.Prior(prior.mean, prior.cov * np.outer(keep, keep))


def one_rig(seed):
    """Everything asked of one drifted camera: {name: (errors px, stated px)}."""
    truth, rolls = benched(seed)
    bench = replace(rolls, rolling=False)
    rng = np.random.default_rng(1000 + seed)
    prior = drift.prior(bench)
    out = {"bench": (far_error(truth, bench), 0.0)}

    def put(name, tr, rig, prior):
        try:
            sol = bd.calibrate(tr, rig, prior, seed)
        except ValueError:                             # refused: as wrong as the bench, and it says so
            out[name] = out["bench"][0], np.inf
            return None
        out[name] = far_error(truth, sol.rig), sol.sigma_px()
        return sol

    tr, body, P = walk(truth, rng)
    sol = put("walk", tr, bench, prior)
    out["vehicle"] = int((body[sol.used] > 0).sum()), int((body > 0).sum())
    out["scale"] = sol.scale

    still = tr.take(body == 0, [0])
    P = P[body == 0]
    put("one pair", still, bench, prior)
    put("one pair, lens held", still, bench, held(prior, *rigs.LENS_NAMES))
    rho, sig = np.full(len(P), np.nan), np.full(len(P), np.nan)
    i = np.where(np.isfinite(still.obs[:, 0, 0]))[0]
    i = i[np.argmin(np.abs(P[i, 2] - 1 / 150))]
    rho[i], sig[i] = P[i, 2] * (1 + rng.normal(0, 0.01)), 0.01 * P[i, 2]
    put("one known", bd.Tracks(still.obs, still.sig, rho, sig), bench, prior)

    # a sharp corner: every point crosses the picture and the lens with it
    tr, _, _ = walk(truth, rng, frames=7, turn=0.5)
    put("turn", tr, bench, prior)
    short = without_k3(bench)
    put("turn, no k3", tr, short, drift.prior(short))
    put("turn, no k3, held", tr, short, held(drift.prior(short), "k2", "k3"))
    tr, body, _ = walk(truth, rng, near=100.0, far=400.0)
    kept = lambda sol: 0 if sol is None else int((body[sol.used] > 0).sum())
    out["creepers"] = [kept(put("far only", tr, bench, prior))]
    rounds, bd.ROUNDS = bd.ROUNDS, 0
    out["creepers"] += [kept(put("far only, pair by pair", tr, bench, prior)), int((body > 0).sum())]
    bd.ROUNDS = rounds
    tr, _, _ = walk(truth, rng, near=99.0, far=101.0, movers=(), way=(0.9, 0.0, 0.0))
    put("one range", tr, bench, prior)
    tr, _, _ = walk(truth, rng, movers=(0.65,))
    put("vehicle is the majority", tr, bench, prior)
    # 12 degrees a second one way and the other, 1.2 m/s, a readout of 23 ms
    k = np.arange(5)
    swing = np.stack([2e-3 * np.cos(1.9 * k), 5e-3 * np.cos(1.3 * k), 3e-3 * np.cos(2.3 * k), 0 * k, 0 * k, 0.028 + 0 * k], 1)
    tr, _, _ = walk(truth, rng, swing=swing)
    put("on the move", tr, rolls, prior)
    put("on the move, not told", tr, bench, prior)
    tr, _, _ = walk(truth, rng)
    put("stood still, may roll", tr, rolls, prior)
    tr, body, _ = walk(truth, rng, n=700, movers=(), clouds=0.65)
    sol = put("clouds", tr, bench, prior)
    out["on clouds"] = 0 if sol is None else int((body[sol.used] > 0).sum())
    far, bd.NEARER = bd.NEARER, 0.0
    put("clouds, one vote each", tr, bench, prior)
    bd.NEARER = far
    return out


def main():
    truth, bench = benched(1)
    rng = np.random.default_rng(1)
    tr, _, P = walk(truth, rng)
    K = tr.shape[1]
    R = bd.expm(rng.normal(0, 0.05, (K, 3)))
    t = rng.normal(0, 0.3, (K, 3)) - np.arange(K)[:, None] * [0, 0, 0.9]
    P = P[P[:, 2] < 1 / 6]
    S, when = rng.normal(0, 1, (K, 6)) * bd.SWING, rng.uniform(-0.5, 0.5, (len(P), K, 2))
    see = lambda T=truth, R=R, t=t, P=P, S=S, **kw: bd.predict(T, R, t, P, swing=S, when=when, **kw)
    _, z, Jc, Jp, Jx = see(jac=True)
    h = np.where([k[:2] in ("cx", "cy") for k in rigs.NAMES], 1e-3, 1e-6)
    worst = 0.0
    for J, move, steps in (
            (Jc, lambda d: see(T=truth.moved(truth.c + d))[0], np.diag(h)),
            (Jp, lambda d: see(R=bd.expm(d[:3])[None] @ R, t=t + d[3:6], S=S + d[6:])[0], np.eye(12) * 1e-6),
            (Jx, lambda d: see(P=P + d)[0], np.eye(3) * 1e-8)):
        for j, d in enumerate(steps):
            by_hand = (move(d) - move(-d)) / (2 * d.sum())
            worst = max(worst, np.abs(by_hand - J[..., j]).max() / np.abs(J[..., j]).max())
    check("its derivatives against moving each number (1)", worst < 1e-6, "%.0e of the largest" % worst)

    got = parallel(one_rig, list(range(RIGS)))
    E = lambda name: np.abs(np.array([g[name][0] for g in got]))
    S = lambda name: np.array([g[name][1] for g in got])
    rms = lambda name: float(np.sqrt((E(name) ** 2).mean()))
    honest = lambda name: float(np.sqrt(np.mean((E(name).max(1) / S(name)) ** 2)))
    say = lambda name: "%.3f px rms at 100 m, %.3f stated, %.1f of its own sigma" % (rms(name), np.median(S(name)), honest(name))

    check("walking 3.6 m brings %d drifted cameras back to half the budget's floor (2)" % RIGS, rms("walk") < HALF < rms("bench"),
          "%.2f px rms before; %s" % (rms("bench"), say("walk")))
    fair = lambda name: 0.4 < honest(name) < 2.5
    check("the error left is the size it says (2)", fair("walk"), "%.2f" % honest("walk"))
    on = [sum(g["vehicle"][k] for g in got) for k in (0, 1)]
    check("nothing on the vehicle is taken for ground (2)", on[0] < 0.002 * on[1], "%d of %d points" % tuple(on))

    check("one pair alone: the error is the size it says, and it says it is large (3)",
          fair("one pair") and np.median(S("one pair")) > 0.5, say("one pair"))
    check("must fail: one pair with the lens held perfect (3)", honest("one pair, lens held") > 3, say("one pair, lens held"))
    check("one known distance at 150 m closes it (4)", rms("one known") < 0.3 * rms("one pair") and fair("one known"), say("one known"))
    check("a corner turned is solved as well as a straight walk (5)", rms("turn") < HALF and fair("turn"), say("turn"))
    check("and from a bench that left k3 out (5)", rms("turn, no k3") < HALF and fair("turn, no k3"), say("turn, no k3"))
    check("must fail: k2 and k3 held there (5)", rms("turn, no k3, held") > 2 * rms("turn, no k3") and not fair("turn, no k3, held"), say("turn, no k3, held"))
    check("points all beyond 100 m, a third of them creeping along (6)", rms("far only") < HALF and fair("far only"), say("far only"))
    whole, pairs, there = (sum(g["creepers"][k] for g in got) for k in range(3))
    check("one in a hundred of those is taken for still, at most (6)", whole < 0.01 * there, "%d of %d" % (whole, there))
    check("must fail: looked for from pair to pair only (6)", pairs > 3 * whole, "%d of %d" % (pairs, there))
    check("a scene all at 100 m, walked along: unknown, and it says so (6)", np.median(S("one range")) > 0.5 and fair("one range"), say("one range"))
    check("two thirds of the view on one vehicle: it calibrates on that (8)", rms("vehicle is the majority") < HALF, say("vehicle is the majority"))

    check("pictures read out line by line on the move (9)", rms("on the move") < 0.1 and honest("on the move") < 3
          and rms("on the move") < 1.5 * rms("stood still, may roll"), "%s; stood still %s" % (say("on the move"), say("stood still, may roll")))
    check("two corners in three on drifting clouds (10)", rms("clouds") < HALF and fair("clouds") and not any(g["on clouds"] for g in got), say("clouds"))
    check("must fail: with one vote each (10)", rms("clouds, one vote each") > 5 * rms("clouds"), say("clouds, one vote each"))
    check("must fail: and the solver not told (9)", rms("on the move, not told") > 3 * rms("on the move"), say("on the move, not told"))

    bench = replace(bench, rolling=False)
    tr, _, _ = walk(truth, rng, frames=8)
    tr.obs[: len(tr.obs) // 2, 3:] = np.nan             # half the points end at the third pair, the rest begin after it
    tr.obs[len(tr.obs) // 2:, :3] = np.nan
    sol = bd.calibrate(tr, bench, drift.prior(bench))
    e = np.abs(far_error(truth, sol.rig)).max()
    check("a chain that breaks is solved over its longer half (7)", sol.frames == [3, 4, 5, 6, 7] and len(sol.notes) == 2
          and e < 3 * sol.sigma_px() < 0.3, "%s; %.3f px, stated %.3f" % (sol.notes, e, sol.sigma_px()))
    tr, _, _ = walk(truth, rng, movers=(0.3, 0.35))
    sol = None
    try:
        sol = bd.calibrate(tr, bench, drift.prior(bench))
        said = "%d frames, %s" % (len(sol.frames), sol.notes)
    except ValueError as e:
        said = str(e)
    check("a scene of three equal parts is refused (8)", sol is None or len(sol.frames) == 1 and sol.sigma_px() > 0.5, said)
    return check.done()


if __name__ == "__main__":
    sys.exit(main())
