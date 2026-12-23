"""What goes into the camera and what it is up against: prices, weights, optics.

Facts, not choices; design.py does the choosing.  PRICES WERE READ OFF
robu.in ON 2026-12-23, in rupees, tax included, one off.  They will drift:
re-read them before quoting one.  A weight marked [VERIFY] was not published
and is an estimate; put the part on a scale.

THE MODULE CHANGED UNDER US.  Raspberry Pi's PCN 62 (24 August 2026) moves
Camera Module 2 from Sony's IMX219 to the IMX355 for units built from
November 2026, with both in the shops into January 2027.  Same picture size,
near enough the same optics, a different sensor.  A PAIR MUST BE TWO OF THE
SAME: `rpicam-hello --list-cameras` names the sensor.  field/capture.py
refuses a mixed pair.
"""
from dataclasses import dataclass
from math import atan, degrees

from truss.spec import Module2

ROBU = "https://robu.in/product/"
PI_DOCS = "https://www.raspberrypi.com/documentation/"


# ================================================================== CAMERAS
@dataclass(frozen=True)
class Camera:
    name:      str
    inr:       int                 # one camera with its lens
    mass_g:    float               # with its lens
    W:         int
    H:         int
    f_px:      float               # at W
    sharp_W:   int                 # the picture width at which the lens still
                                   # separates neighbouring pixels: a match is
                                   # good to a fraction of a pixel of THAT width
    fps:       float               # at full size, which for a rolling shutter
                                   # is also about how long a readout takes
    shutter:   str
    source:    str

    @property
    def hfov(self):
        return 2 * degrees(atan(self.W / 2.0 / self.f_px))


# Module 2's pixel is 1.12 um behind an f/2 lens, whose diffraction spot alone
# is 2.7 um across, and its colours are interleaved: nobody should expect it to
# separate all 3280 columns.  1640 is what every such module does manage and
# what the budget is quoted at; whatever a real one does better is a gain.
# [VERIFY: `python3 -m stereo.field sharp` reads the scatter of one scene at both sizes]
MODULE_2 = Camera("Camera Module 2", 1748, Module2.MASS, 3280, 2464, Module2.f_px(), 1640, 21.2,
                  "rolling", ROBU + "raspberry-pi-camera-module-2/ ; " + PI_DOCS + "accessories/camera.html")
# 1.55 um pixels behind an 8 mm lens sold for this 12 Mpx sensor.  The board's
# weight is the vendor's; the lens's is not published [VERIFY, 5 g allowed].
HQ_8MM = Camera("HQ Camera M12 + 8 mm lens", 6499 + 2899, 30.4 + 5.0, 4056, 3040, 8.0 / 1.55e-3, 2028, 10.0,
                "rolling", ROBU + "raspberry-pi-m12-hq-camera/ ; " + ROBU
                + "official-raspberry-pi-m12-lens-12-megapixel-8mm-portrait-lens-56-deg-fov/")
CAMERAS = (MODULE_2, HQ_8MM)


# ================================================================ THE REST
CABLE_INR = 399                    # Waveshare, 22 to 15 pin, one for each camera
CABLE_MM = 500                     # the longest there is
CABLE_G = 3.5                      # [VERIFY] from its size: 500 x 12 x 0.3 mm
CABLE_SPARE_MM = 25                # lost to the two connectors and the bends
CABLE_SOURCE = ROBU + "waveshare-500mm-fpc-flexible-cable-22pin-to-15pin/"

# solid pultruded carbon, sold in packs of two 1 m lengths: diameter, mm -> INR a pack
ROD_PACK_INR = {1.5: 179, 2.0: 339, 3.0: 429}
ROD_PACK_MM = 2 * 1000.0
ROD_SOURCE = ROBU + "pultruded-carbon-fibre-rod-solid-2mm-1000mm/ (and -1-5mm-, -3mm-)"

# what else is sold by the metre (bars.py), (outer, inner) mm -> INR for one: hollow carbon tubes, "3K roll-wrapped",
# where the shop does not say how many fibres run along the tube; "pultruded, 100% unidirectional", where all of them
# do, the thin one in packs of two; and aluminium profile, 20 x 20 with a slot in each side
WOUND_INR = {(16, 14): 1259, (20, 18): 1619, (25, 23): 2259, (28, 26): 2350, (40, 36): 4990}
WOUND_SOURCE = "https://robu.in/product-category/tubes-and-rods/"
DRAWN_INR = {(12, 10): 1249 / 2, (20, 16): 2939}           # the thick one's price is of 2026-10-02
DRAWN_SOURCE = ROBU + "pultruded-carbon-fiber-tube-hollow-12mmod-10mmid-1000mml/ (and -20mmod-16mmid-)"
PROFILE_INR = 459
PROFILE_SOURCE = ROBU + "easymech-20x20-t-slot-aluminium-extrusion-profile-1000-mm/"

# epoxy, thread, two camera collars and a printed cradle for the computer
SUNDRIES_INR = 500                 # [VERIFY] an allowance, not a price
CRADLE_G = 12.0                    # [VERIFY] printed, holds the Pi and both cables' ends

PI5_INR = {"1 GB": 5449, "2 GB": 9109, "4 GB": 13459, "8 GB": 20049}
PI5_G = 50.0                       # [VERIFY] not published by Raspberry Pi; board alone, no cooler
PI5_SOURCE = "https://robu.in/product-category/raspberry-pi-5/"

# Two of the same camera on one Pi start their frames within "several tens of
# microseconds" of each other in software (rpicam's --sync server / client).
SYNC_S = 50e-6
SYNC_SOURCE = PI_DOCS + "computers/camera_software.html"


# ============================================================ WHAT IS ON SALE
@dataclass(frozen=True)
class Rival:
    """Something else that tells range, as its maker or the shop describes it."""
    name:      str
    inr:       int                 # None: not sold here
    mass_g:    float
    claim:     str
    reach_m:   float               # the furthest range an accuracy is stated
                                   # at, or for a lidar a return is claimed at
    rel:       float = None        # a depth camera's stated error there, relative
    one_spot:  bool = False        # and not a whole view
    source:    str = ""


ZED_SHEET = "https://robu-prod-media.s3.ap-south-1.amazonaws.com/uploads/2024/06/ZED_2i_Datasheet.pdf"
DEPTH_LIST = "https://robu.in/product-category/iot-and-wireless/cameras/depth-camera"
LIDAR_LIST = "https://robu.in/product-category/sensor/lidar"
# From the first 40 items of each of the shop's two lists, which is what a
# page shows: something further down may have been missed.
RIVALS = (
    Rival("ZED 2i", 96599, 229.0, "< 7% up to 30 m", 30.0, 0.07, source=ZED_SHEET),
    Rival("OAK-D Long Range", 100999, 415.0, "< 8% at 27.6 m", 27.6, 0.08,
          source="https://docs.luxonis.com/hardware/products/OAK-D%20LR"),
    Rival("TF03-180", 28998, None, "one point at a time", 180.0, one_spot=True,
          source=ROBU + "benewake-tf03-180m-long-distance-laser-lidar-rangefinder-for-drones-uav-uas-robots/"),
    Rival("GRF-250", 48357, 10.7, "one point at a time", 250.0, one_spot=True,
          source="https://oldwp.robu.in/product/light-ware-lidar-grf-250-250-m/"),
    Rival("Livox Mid-360S", 125611, None, "scanning lidar", 40.0, source=LIDAR_LIST),
    Rival("RoboSense E1R", 171189, None, "scanning lidar", 75.0, source=LIDAR_LIST),
    Rival("RoboSense Fairy, 96 beams", 204325, 350.0, "scanning lidar, 0.5 cm", 150.0, source="https://www.robosense.ai/en/rslidar/Fairy"),
    Rival("Hesai XT16", 504819, 800.0, "scanning lidar, 1 cm", 120.0, source="https://www.hesaitech.com/product/xt32/"),
    Rival("RoboSense EM4", 692550, None, "scanning lidar", 300.0, source="https://www.robosense.ai/en/rslidar/EM4"),
    Rival("NODAR HDK, 1 m bar", None, 3360.0, "0.19 to 0.44 m at 100 m; not sold here", 100.0, 0.0044,
          source="https://nodarsensor.com/hdk/datasheet"),
)
