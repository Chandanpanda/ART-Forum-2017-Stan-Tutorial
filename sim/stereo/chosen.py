"""The camera the sweep chose, and what it was chosen for.

A RECORD, NOT A CONSTANT, as spine/chosen.py is: every number here is an
output of scripts/stereo/sweep_camera.py on 2026-12-23's prices, and
check_design works them out again.  Re-run the sweep when a price, a part's
weight or a measured error changes, and replace this.

THE CHOICE: two Camera Module 2 on a 910 mm truss, a 70 mm triangle with 35
degree diagonals, 2 mm chords and a 1.5 mm web.

    baseline            0.949 m, 62 degrees of view
    weight              64 g, and about 114 with a Raspberry Pi 5 on it
    parts               6259 rupees for one, 5789 each for ten, without the Pi
    strength            2.0 kg pressed fore or aft on one camera, the bar
                        held in its middle, before a rod buckles; 2.3 up or
                        down, 35 along the bar
    1 sigma of one      0.18 m at 30 m, 1.94 m at 100 m if the lens is only
    reading             good to half the sensor's pixels; 0.10 and 1.05 m if
                        it is good to all of them

THE LENS IS THE LARGEST UNKNOWN, a factor of 1.8, and one picture of a real
scene settles it: `python3 -m stereo.field sharp`.

WHAT BINDS.  At 100 m the matching is 1.48 m of the 1.94 and what the
recalibration leaves is 1.16; the whole bar, its weight, the sun on one side
of it and a warm day together, is 0.45.  So nothing is to be had from more
carbon.  The length is the camera cables': 500 mm is the longest Raspberry
Pi's kind comes in, with the computer in the middle.  The rods' thickness is
what handling asks: with 1.5 mm chords it would see as well, and a push of
0.6 kg would break it.

THE OTHERS, chosen the same way:

    SHORT      500 mm, fits a rucksack: 49 g, and 3.36 m at 100 m
    LONG_LENS  HQ sensor behind an 8 mm lens: 1.21 m at 100 m for 131 g and
               21559 rupees, and 43 degrees of view instead of 62
    IN_STOCK   what 3 mm and 1.5 mm rods make, the two kinds already on the
               shelf: as good as CHOSEN and stronger, 17 g heavier.  The
               first one to build
"""
from . import parts
from .design import Design

CHOSEN = Design(parts.MODULE_2, 910.0, 70.0, 35.0, 2.0, 1.5)
SHORT = Design(parts.MODULE_2, 500.0, 60.0, 45.0, 1.5, 1.5)
LONG_LENS = Design(parts.HQ_8MM, 910.0, 85.0, 45.0, 2.0, 1.5)
IN_STOCK = Design(parts.MODULE_2, 910.0, 70.0, 40.0, 3.0, 1.5)

# (design, g, INR, m at 100 m with a soft lens, with a sharp one)
RECORD = ((CHOSEN, 64, 6259, 1.94, 1.05), (SHORT, 49, 5581, 3.36, 1.75), (LONG_LENS, 131, 21559, 1.21, 0.86), (IN_STOCK, 81, 6010, 1.93, 1.03))
