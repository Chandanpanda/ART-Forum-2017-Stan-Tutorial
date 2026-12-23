"""The stereo camera, from a program of your own.

Copy this one file next to it.  It needs Python 3 and nothing else, on any
computer on the camera's Wi-Fi, or on the camera's own Raspberry Pi.  The
camera hands it out:  http://raspberrypi.local:8000/stereo_camera.py

    from stereo_camera import Camera

    camera = Camera("raspberrypi.local")             # or its number, 10.42.0.1 on the Wi-Fi it makes itself
    for look in camera:                              # the latest each time, for as long as you like
        if look.points:
            near = min(look.points, key=lambda p: p.range)
            print("the nearest is %.1f m away, give or take %.1f" % (near.range, near.error))

And what is at a pixel of the picture, which is where whatever finds things in
pictures says that something is:

    look = camera.look()
    with open("now.jpg", "wb") as f:
        f.write(look.picture())
    thing = look.at(812, 640)                        # None where there is nothing to measure by
    if thing and thing.beyond > 50:
        print("clear for 50 m")

To see whether it answers:

    python3 stereo_camera.py raspberrypi.local
"""
import http.client
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import NamedTuple

PATIENCE_S = 15.0         # it waits 10 s for a picture itself before it says that there is none


class Point(NamedTuple):
    """Something it has measured.  What is too far off to say has no range,
    only something it is beyond."""
    u: float                      # px: where it is in the picture, from the left edge
    v: float                      # and from the top
    beyond: float                 # m: it is further than this, 40 times in 41
    x: float = math.inf           # m: how far to the right of the left lens it is
    y: float = math.inf           # how far down
    z: float = math.inf           # and how far forward
    range: float = math.inf       # m: straight from the left lens to it
    error: float = math.inf       # m: that is right to this two times in three, and to twice this 19 times in 20


class Trouble(Exception):
    """What is wrong, in words."""


class Look:
    """One look at the view, and what was measured in it."""

    def __init__(self, camera, told):
        self.camera, self.id = camera, told["id"]
        self.points = [Point(**p) for p in told["points"]]
        self.size, self.f = tuple(told["size"]), told["f"]                 # px: the picture, across and down, and its focal length
        self.time = told["t"]                                              # when it was taken, by the camera's clock, which may be wrong
        self.taken = time.monotonic() - told["age"]                        # and by this computer's time.monotonic()
        self.moved = told["moved"]                                         # the cameras have moved since they were calibrated: walk
        self.rough = told["rough"]                                         # or have not been walked with at all yet
        self.walk = told["walk"]                                           # how the walk goes: its "state", and "why"

    @property
    def age(self):
        """s since its pictures were taken."""
        return time.monotonic() - self.taken

    def at(self, u=None, v=None):
        """What is at that pixel of its picture, or in the middle: a Point, or
        None where there is nothing to measure by.  Its u and v are where it
        was measured, which may be beside a pixel that has nothing itself."""
        p = json.loads(self.camera.ask("range", id=self.id, **({} if u is None else dict(u=float(u), v=float(v)))))["point"]
        return p and Point(**p)

    def picture(self):
        """The left camera's picture as a JPEG file has it, grey, and straight
        as the points have it.  Once asked for, the camera keeps this look for
        you until eight more have been asked for, however long that takes."""
        return self.camera.ask("picture.jpg", id=self.id)


class Camera:
    def __init__(self, host="raspberrypi.local", port=8000):
        self.url, self.last = "http://%s:%s/" % (host, port), 0
        self.open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open        # it is on this network, whatever the way out is

    def look(self):
        """The latest look, and each only once: with none since the last one
        it waits for the next."""
        told = json.loads(self.ask("ranges", after=self.last))
        self.last = told["id"]
        return Look(self, told)

    def __iter__(self):
        return self

    def __next__(self):
        return self.look()

    def walk(self):
        """What the button on the phone does.  Move it on by a good step six
        times in the next four seconds, and it calibrates itself; `walk` of the
        looks that follow says how that went."""
        self.ask("walk", b"{}")

    def ask(self, what, data=None, **about):
        """One question, and the answer as it comes."""
        try:
            with self.open(self.url + what + ("?" + urllib.parse.urlencode(about) if about else ""), data, PATIENCE_S) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            try:
                why = json.loads(e.read())["trouble"]
            except (ValueError, KeyError):
                why = "whatever answers at %s is not the camera" % self.url
        except (OSError, http.client.HTTPException) as e:
            why = "nothing answers at %s: %s" % (self.url, getattr(e, "reason", e))
        raise Trouble(why)


def main():
    try:
        for look in Camera(*sys.argv[1:3]):
            p = look.at()
            print("%4d things measured, %.1f s ago.  In the middle: %s" % (
                len(look.points), look.age, "nothing to measure by" if p is None else
                "%.1f m, give or take %.1f" % (p.range, p.error) if p.range < math.inf else "more than %.0f m" % p.beyond))
    except Trouble as e:
        sys.exit(str(e))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
