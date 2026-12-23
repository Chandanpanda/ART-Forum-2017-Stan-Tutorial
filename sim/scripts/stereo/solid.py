"""Points all through the things a bar is made of, and what a camera sees of
them: how the two bars' suites ask whether one thing is in another's way."""
from common import np
from stereo import firstbar as fb
from truss.spec import Module2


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
    """Points all over a camera's cable on its way, half a twist left out."""
    p, out = bar.ribbon(side), []
    for k, (a, b) in enumerate(zip(p, p[1:])):
        across = np.cross(b - a, fb.carried(p[:k + 2], *bar.LEAVES))
        t = np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step) + 1))[:, None, None]
        out.append((a + t * (b - a) + np.linspace(-0.5, 0.5, 9)[None, :, None] * fb.RIBBON_W * across / np.linalg.norm(across)).reshape(-1, 3))
    return np.concatenate(out)


def pictured(P, foot, wider=3.0):
    """How many of the points P are in the picture of a camera whose lens
    stands on its board at `foot`, if it saw `wider` degrees more to every
    side than it does.  The foot is behind the glass."""
    d = P - foot
    w, h = (np.tan(np.radians(v / 2 + wider)) for v in Module2.FOV)
    return int(((d[:, 1] > 0.5) & (np.abs(d[:, 0]) < w * d[:, 1]) & (np.abs(d[:, 2]) < h * d[:, 1])).sum())


def screwed(part, places, axis):
    """Which of `places`, points 2 mm down a screw from the board it holds, lie
    in a hole of the printed part with plastic all round to cut a thread in.
    `axis`: the way the screws point."""
    a, (u, v) = np.arange(8) * np.pi / 4, (np.eye(3)[(axis + k) % 3] for k in (1, 2))
    ring = (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v) * (fb.PILOT_D / 2 + 0.3)
    return [part.distance(np.array(q))[0] > fb.PILOT_D / 2 - 0.1 and bool((part.distance(np.array(q) + ring) < 0).all()) for q in places]
