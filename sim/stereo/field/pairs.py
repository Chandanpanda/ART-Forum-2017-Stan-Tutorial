"""A folder of stereo pairs, the one thing the field tools share.

    0000_L.png  0000_R.png  0000.json
    0001_L.png  0001_R.png  0001.json  ...

Pictures are single channel or are read as such, straight off the sensor:
not undistorted, not cropped, not scaled differently from one another.  And
NOT JPEG: it codes a picture in squares of 8 px that lie in the same places in
both, so on a bland surface, a road far off or a painted wall, the squares
match one another at 0, 8, 16 px and that is read for a range.  The json is
optional and so is everything in it:

    t           s, when it was taken
    temp_L, temp_R   C, the sensors' own thermometers
    temp_cpu    C
    sensor      the sensor's name, the same in both
    cameras     the numbers the two have on their computer, the left one's first
    readout_us  from the first line of a picture to the last
"""
import json
import os
from dataclasses import dataclass, field

import cv2

from .. import match


@dataclass
class Pair:
    left:  str
    right: str
    meta:  dict = field(default_factory=dict)
    shrink: int = 1                    # how many pixels, each way, are averaged into one when it is read

    @property
    def name(self):
        return os.path.basename(self.left).split("_L")[0]

    def read(self):
        out = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in (self.left, self.right)]
        if out[0] is None or out[1] is None or out[0].shape != out[1].shape:
            raise ValueError("%s: the two pictures are missing or differ in size" % self.name)
        return [match.shrink(im, self.shrink) for im in out]


def load(folder, shrink=1):
    """The folder's pairs, in the order of their names."""
    out = []
    for n in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(n)
        if not stem.endswith("_L") or ext.lower() not in (".png", ".jpg", ".jpeg", ".pgm", ".tif", ".tiff"):
            continue
        right = os.path.join(folder, stem[:-1] + "R" + ext)
        if not os.path.exists(right):
            raise ValueError("%s has no right picture" % n)
        side = os.path.join(folder, stem[:-2] + ".json")
        meta = {}
        if os.path.exists(side):
            with open(side) as f:
                meta = json.load(f)
        out.append(Pair(os.path.join(folder, n), right, meta, shrink))
    if not out:
        raise ValueError("no pairs named like 0000_L.png and 0000_R.png in %s" % folder)
    return out


def save(folder, k, L, R, meta=None):
    os.makedirs(folder, exist_ok=True)
    fast = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    for im, side in ((L, "L"), (R, "R")):
        if not cv2.imwrite(os.path.join(folder, "%04d_%s.png" % (k, side)), im, fast):
            raise OSError("could not write to %s" % folder)
    with open(os.path.join(folder, "%04d.json" % k), "w") as f:
        json.dump(meta or {}, f, indent=1)
