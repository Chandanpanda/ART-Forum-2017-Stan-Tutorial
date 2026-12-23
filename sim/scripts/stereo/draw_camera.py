"""Draw the chosen camera, rod by rod, from the model its numbers come from.

    python3 sim/scripts/stereo/draw_camera.py [--out sim/stereo/camera.png]

The picture is of `chosen.CHOSEN.model`: every rod is one the frame solver
knew about, as thick as it is, and the figures beside it are worked out here.
The boards, the lenses and the collar's plate are sketched onto it.  Needs
matplotlib, which nothing else here does.
"""
import argparse
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from common import np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from stereo import chosen

HERE = os.path.dirname(os.path.abspath(__file__))
CHORD, WEB, GREY, TEXT, BOARD = "#1f2328", "#4b5563", "#6b7280", "#374151", "#2f7d4f"
X, Y, Z = np.eye(3)       # along the bar, away from what is looked at, up


class View:
    """A drawing of the bar on its own axes: `width` mm across, looked at
    from `az` degrees round and `el` degrees up, centred on `mid`."""

    def __init__(self, fig, box, width, az, el, mid):
        a, e = np.radians(az), np.radians(el)
        eye = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
        right = np.array([np.cos(a), np.sin(a), 0.0])
        self.V = np.stack([right, np.cross(eye, right), eye])
        w, h = fig.get_size_inches() * box[2:]
        c = self.at(mid)
        self.ax = ax = fig.add_axes(box)
        ax.set_xlim(c[0] - width / 2, c[0] + width / 2)
        ax.set_ylim(c[1] - width * h / w / 2, c[1] + width * h / w / 2)
        ax.set_aspect("equal")
        ax.axis("off")
        self.points_mm = w * 72 / width          # points on paper to a millimetre of bar

    def at(self, p):
        return self.V @ np.asarray(p, float)

    def rod(self, a, b, dia, colour):
        a, b = self.at(a), self.at(b)
        z = 1000 + (a[2] + b[2]) / 2             # what is nearer is drawn later, with an edge to stand off from what it hides
        for grow, c, dz in ((0.9, "white", 0.0), (0.0, colour, 0.1)):
            self.ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=(dia + grow) * self.points_mm, solid_capstyle="round", zorder=z + dz)

    def patch(self, P, colour, dz=0.0, edge="white", **k):
        q = np.asarray(P) @ self.V.T
        self.ax.add_patch(Polygon(q[:, :2], closed=True, facecolor=colour, edgecolor=edge, lw=0.8, zorder=1000 + q[:, 2].mean() + dz, **k))

    def plate(self, c, u, v, w, h, colour, dz=0.0):
        self.patch([np.asarray(c, float) + sx * u * w / 2 + sy * v * h / 2 for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))], colour, dz)

    def label(self, text, p, dx, dy):
        p = self.at(p)
        self.ax.annotate(text, p[:2], (p[0] + dx, p[1] + dy), fontsize=11, color=CHORD, ha="center", va="center", zorder=5000,
                         arrowprops=dict(arrowstyle="-", color=GREY, lw=0.9), bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9))


class Bar:
    """The frame model in mm, turned the way it is held (Design.axes)."""

    def __init__(self, design):
        m, held = design.model, design.axes
        self.N = N = m.nodes @ np.stack([held["along the bar"], -held["fore and aft"], held["up and down"]], 1) * 1e3
        self.rods = [q for q in m.members if q.material.rho > 0]          # the massless ones stand for the housing
        self.lens = {f: float(m.face_centre(f)[0] * 1e3) for f in ("left", "right")}
        self.middle = (self.lens["left"] + self.lens["right"]) / 2
        on = sorted({k for q in m.members if q.tag == "platform" for k in (q.i, q.j)})
        self.collar = {f: np.array([N[k] for k in on if (N[k][0] < self.middle) == (f == "left")]) for f in self.lens}

    def nearest(self, tag, x, z):
        """The middle of the rod of a kind that is nearest to (x, z), on the
        side towards the reader."""
        P = [(self.N[q.i] + self.N[q.j]) / 2 for q in self.rods if q.tag.startswith(tag)]
        return min(P, key=lambda p: abs(p[0] - x) + abs(p[2] - z) + 0.3 * p[1])

    def draw(self, view, upto=np.inf):
        for q in self.rods:
            if min(self.N[q.i][0], self.N[q.j][0]) < upto:
                view.rod(self.N[q.i], self.N[q.j], 2e3 * np.sqrt(q.section.A / np.pi), CHORD if q.tag.startswith("chord") else WEB)
        for f, x in self.lens.items():
            if x < upto:
                self.camera(view, x, self.collar[f])

    @staticmethod
    def camera(view, x, collar):
        view.plate([x, 1.0, 0.0], X, Z, 25, 24, BOARD, 6)
        o = np.argsort(np.arctan2(*(collar - collar.mean(0))[:, [2, 0]].T))
        view.patch(collar[o] - [0, 1.5, 0], "#c9ced6", 9, "#8b939e", alpha=0.96)
        for c, u, v, w, h in (((x, -7.5, 0), X, Z, 8.5, 8.5), ((x + 4.25, -4.8, 0), Y, Z, 5.4, 8.5), ((x, -4.8, 4.25), X, Y, 8.5, 5.4)):
            view.plate(c, u, v, w, h, "#2b2f36", 14)
        t = np.linspace(0, 2 * np.pi, 40)
        view.patch(np.array([x, -7.8, 0.0]) + 3.1 * np.outer(np.cos(t), X) + 3.1 * np.outer(np.sin(t), Z), "#0b0d10", 20, "#9aa3ad")


def computer(view, x):
    c = np.array([x, 0.0, -46.0])
    view.plate(c, X, Y, 85, 56, BOARD, -200)
    for dx, dy, w, h, colour in ((-22, 14, 14, 14, "#22262c"), (12, 0, 15, 15, "#22262c"), (34, -16, 16, 18, "#c7ccd3"), (34, 6, 16, 18, "#c7ccd3")):
        view.plate(c + [dx, dy, 2.5], X, Y, w, h, colour, -190)
    p = view.at(c - [0, 28, 0])
    view.ax.text(p[0], p[1] - 9, "Raspberry Pi 5", ha="center", va="top", fontsize=11, color=GREY)


def figures(d):
    """What is written beside the picture, off the design itself."""
    a, b = ([float(d.error(z, sharp=s)) for s in (True, False)] for z in (100.0, 30.0))
    return ("%.0f g without the Pi" % sum(d.mass().values()),
            "Off by %.0f to %.0f m at 100 m (computed)\n%.2f to %.2f m at 30 m\n%.0f° view\nHolds %.0f kg pressed on one camera\n₹%s of parts from robu.in"
            % (*a, *b, d.camera.hfov, np.floor(min(d.push_kg.values())), format(round(sum(d.cost().values())), ",")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "stereo", "camera.png"))
    a = ap.parse_args()
    d = chosen.CHOSEN
    bar = Bar(d)
    fig = plt.figure(figsize=(12.6, 6.0), dpi=200, facecolor="white")

    whole = View(fig, (0.02, 0.50, 0.96, 0.40), 1060.0, -16, 24, (bar.middle, 0, 13))
    bar.draw(whole)
    computer(whole, bar.middle)
    p, q = (whole.at((bar.lens[f], 0, 84.0)) for f in ("left", "right"))
    whole.ax.annotate("", p[:2], q[:2], arrowprops=dict(arrowstyle="<->", color=GREY, lw=1.1))
    whole.ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 7, "%.2f m between the lenses" % d.baseline, ha="center", va="bottom", fontsize=12, color=CHORD,
                  rotation=np.degrees(np.arctan2(q[1] - p[1], q[0] - p[0])), rotation_mode="anchor")

    end = View(fig, (0.02, 0.02, 0.46, 0.46), 232.0, -28, 20, (52.0, 0, -4.0))
    bar.draw(end, upto=230.0)
    end.label("Camera Module 2, 3 g", (bar.lens["left"] - 11, -7, -9), -4, -34)
    end.label("six carbon struts\nto a small collar", bar.nearest("strut", -8, 25), -10, 24)
    end.label("2 mm carbon chord", bar.nearest("chord", 60, 35), 0, 17)
    end.label("1.5 mm diagonals", bar.nearest("diag", 150, -20), 8, -41)

    head, rest = figures(d)
    fig.text(0.56, 0.40, head, fontsize=20, color=CHORD, weight="bold", va="top")
    fig.text(0.56, 0.315, rest, fontsize=13, color=TEXT, va="top", linespacing=1.6)
    fig.savefig(a.out)
    print("%s: %s; %s" % (os.path.normpath(a.out), head, rest.replace("\n", "; ")))


if __name__ == "__main__":
    main()
