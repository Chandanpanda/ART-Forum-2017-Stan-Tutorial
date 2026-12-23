"""A light stereo camera that is right at long range, and stays right.

The structure is sim/truss and sim/spine; this is the camera on it: what it
is worth (budget, design, chosen), how a pair of pictures becomes ranges
(match, tracks), how the camera finds its own calibration again by being
walked a few steps (bundle, drift), what is run on it in the field (field),
and a renderer to try all of that on places whose ranges are known (scene).
README.md says what was found.
"""
