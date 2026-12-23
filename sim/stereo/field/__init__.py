"""The camera in the field: what is run on the Raspberry Pi, or on any
computer the pictures are copied to.

    python3 -m stereo.field live                            ranges as you point it, on a web page for the phone in your hand.
                                                            The first time it leads through the calibration
    python3 -m stereo.field board    board.pdf              the chessboard that takes, to print
    python3 -m stereo.field example  DIR                    a walk nobody took, to try `live --from DIR` on before there is a camera

and what that is made of, one at a time:

    python3 -m stereo.field capture  DIR --count 5          two cameras -> a folder of pairs
    python3 -m stereo.field bench    DIR --square 33        pictures of the board -> rig.json
    python3 -m stereo.field walk     DIR --rig rig.json     pairs from several places -> rig.json, recalibrated
    python3 -m stereo.field known    DIR --rig rig.json --at 1700 1210 --range 412     one known distance does it too
    python3 -m stereo.field measure  DIR --rig rig.json     ranges, with their error, and a picture of them
    python3 -m stereo.field sharp    DIR --rig rig.json     how many of the lens's pixels are worth having
    python3 -m stereo.field drift    DIR                    a still scene for an hour: what the warmth moves

A program of your own asks `live` by way of stereo_camera.py, which is there to
be copied, and a robot by way of stereo_camera_ros.py.

Every one that reads pictures takes --shrink 2, for a lens that `sharp` finds
too soft for its sensor: the errors quoted are those of a picture sharp to
the pixel.  Run from sim/.  Everything but `capture` works on a FOLDER OF PAIRS
(pairs.py), so it runs on the rendered ones in scripts/stereo/check_field.py
and on pairs taken by any other program alike; `live --from DIR` too.

THE CAMERAS THEMSELVES HAVE NOT BEEN MET.  `capture` and `live` take pictures
through Picamera2, written from its manual and tried on a stand-in for it
(check_live), not on a real Pi.

Needs numpy and OpenCV (python3-opencv), and python3-picamera2 to capture.
"""
