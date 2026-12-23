# `sim/stereo`: a light camera that is right at long range

![The camera: two small cameras on the ends of a carbon truss, with a Raspberry Pi in the middle](camera.png)

Two small cameras a metre apart on the carbon truss, and the software that
keeps them honest. `sim/spine` answers how little the bar bends; this package
answers what the whole camera is worth in metres at 100 m, picks the parts,
and solves the problem that turned out to be the hard one: **no camera this
light keeps its calibration, so it has to be able to find it again by
itself, outdoors, in the hands of someone who has never calibrated anything.**

```
python3 sim/scripts/stereo/check_all.py         # every check, about ten minutes on four cores
python3 sim/scripts/stereo/sweep_camera.py      # what to build, half a minute
cd sim && python3 -m stereo.field --help        # what is run on the Raspberry Pi
```

What it is like to use can be tried now, on any computer and a phone, with no camera:
[Before there is a camera](#live-as-you-point-it). And the part that matters can be tried
[with two cameras you already have](#with-two-cameras-you-already-have).

NOTHING HERE HAS BEEN MEASURED ON OUR OWN HARDWARE YET. The matching and
the calibration were measured on other people's cameras (Argoverse 2's stereo
pair, judged by its lidar), the bar is a frame model, and the rest is
rendered. "What to measure first" below is the short list that settles it.

## The camera

| | chosen | short | long lens |
|---|---|---|---|
| cameras | 2 × Camera Module 2 | 2 × Camera Module 2 | 2 × HQ sensor + 8 mm lens |
| bar | 910 mm | 500 mm | 910 mm |
| weight, without a computer | **64 g** | 49 g | 131 g |
| parts for one, robu.in, 2026-12-23 | **₹6,259** | ₹5,581 | ₹21,559 |
| view | 62° | 62° | 43° |
| 1 σ at 100 m, lens soft / sharp | **1.9 m / 1.05 m** | 3.4 m / 1.75 m | 1.2 m / 0.86 m |
| push on one camera before a rod buckles | 2.0 kg | 2.1 kg | 2.5 kg |

A Raspberry Pi 5 adds about 50 g [VERIFY] and ₹5,449 or more. "Soft" is a lens
that only fills every second pixel, which is what every Module 2 can be
counted on for; one picture tells which it is (`stereo.field sharp`).

`design.choose` takes the smallest product of error and weight among the bars
that can be built and that survive handling; `chosen.py` is the record and
`check_design` works it out again. What it says about the design:

- **More carbon buys nothing.** Of the 1.9 m at 100 m, matching is 1.48,
  what recalibrating leaves is 1.16, and the bar with its weight, the sun on
  one side of it and a warm day is 0.45.
- **The camera cables set the length**: 500 mm is the longest Raspberry Pi's
  kind comes in, with the computer in the middle.
- **Handling sets the thickness.** With 1.5 mm chords it would see as well and
  break at 0.6 kg.

## The first bar, glued at a table

![The first bar in its four stands: three long rods, a zigzag on each side, a camera at each end, the Pi in the middle, and a flat cable to each camera, one of them with half a twist](firstbar.png)

The bar above has mitred rods and laser-cut collars, which is how the cell in
`sim/truss` would make it. `firstbar.py` is the same triangle as one person
makes it from rods already in the cupboard: every thin rod lies *across* the
two thick ones, tied and glued, so one cut two millimetres long sticks out two
millimetres and that is all. Four printed stands hold the long rods meanwhile.

| | the bar above | the first one |
|---|---|---|
| rods | 2 mm and 1.5 mm | 3 mm and 1.5 mm: 45 pieces, out of 4 and 5 one-metre rods |
| joints | cut to an angle, wound by a machine | laid across, tied by hand, 49 of them |
| between the lenses | 0.95 m | 0.92 m |
| weight, without a computer | 64 g | 77 g |
| parts, robu.in | ₹6,259 | ₹6,189 |
| 1 σ at 100 m, lens soft / sharp | 1.9 m / 1.05 m | 2.0 m / 1.1 m |
| push on one camera: along, fore and aft, up and down | 35, 2.0, 2.3 kg | 24, 4.2, 2.3 kg |

```
python3 sim/scripts/stereo/check_firstbar.py -v          # half a minute: does it fit, hold still and hold
python3 sim/scripts/stereo/firstbar_cad.py FOLDER        # the bar as a 3D design, and how to make it step by step
```

`check_firstbar` tries it with the rods laid two millimetres wrong and with glue
and plastic three to ten times off as well. What came out that no ruler says:

- **The rods behind a camera are the thick ones.** The plate between them is
  plastic, and plastic grows two hundred times as much as carbon when a camera
  warms it. It pushes the rods apart from in front, twists them, and the camera
  turns: up to 0.7 px on thin rods, less than 0.13 px on thick ones, whatever the glue.
- **The Pi may be glued to the bar at one place, never two.** Its own warmth
  then bends the bar by 0.08 px, not 0.016. So it sits on two brackets, one tied
  tight and one that slides.
- **Twelve bays.** Ten would be less to glue and hold 1.7 kg.
- **A fingertip breaks a thin rod** at 1.4 kg, pressed at its middle. Carry the
  bar by its thick ones.
- **One of the two camera cables needs half a twist,** whichever kind is bought.
  They leave the Pi to opposite sides, so one of them reaches its camera with
  its contacts facing the wrong way. The twist costs it 1 mm of the 22 it has over.
- **The power cable needs a plug with a bend in it.** Under the Pi there are
  21 mm when the bar stands on a table.

## Why not one tube, and the bar with two

![Two carbon tubes, one behind the other, through three orange printed blocks: a camera standing on each of the outer two, the Pi lying on the middle one](tubebar.png)

The first thing anybody asks. `bars.py` puts the same two cameras, as far apart, on
what else is sold by the metre, any way up and with the sun on one side:

| a plain bar | weight with the cameras | 1 σ at 100 m, lens soft / sharp | the bar, robu.in |
|---|---|---|---|
| the truss at the top | 64 g | 1.9 / 1.05 m | |
| carbon tube 16 × 14, wound | 99 g | 14.8 / 14.7 m | ₹1,259 |
| carbon tube 12 × 10, pultruded | 79 g | 5.7 / 5.4 m | ₹1,249 for two |
| carbon tube 20 × 16, pultruded | 191 g | 2.8 / 2.2 m | ₹2,939 |
| aluminium profile 20 × 20 | 491 g | 4.4 / 4.1 m | ₹459 |
| aluminium square tube 25 × 1.5 | 391 g | 3.1 / 2.6 m | |
| pine batten 25 × 25 | 297 g | 28 m | |
| PVC pipe 32 | 280 g | 379 m | |

It is the sun, mostly. The side it shines on grows, and the bar bows. A wound tube
bows because fibres that run round it do not stop it growing (half of them are taken
to: the shop does not say), wood because it does not carry the warmth to the other
side. Aluminium does, and hardly bows; it sags, and that turns the cameras whenever
the bar is held another way up.

Two tubes, one behind the other, can only bow if one of them grows longer than the
other, and a tube whose fibres all run along it hardly grows. `tubebar.py` is that:
the pair for ₹1,249, as they come, in three printed blocks that need no supports.

| | the truss glued at a table | two tubes in three blocks |
|---|---|---|
| to make | 45 pieces to cut, 49 ties, six printed parts and four stands | nothing to cut, eight rings to glue, three printed blocks |
| between the lenses | 0.92 m | 0.89 m |
| weight, without a computer | **77 g** | 171 g |
| parts, robu.in | ₹6,189 | ₹6,043 |
| 1 σ at 100 m, lens soft / sharp | 2.0 m / 1.1 m | 2.0 m / 1.1 m |
| push on one camera: along, fore and aft, up and down | 24, 4.2, 2.3 kg | 6.1, 2.8, 5.8 kg |
| a fingertip on one rod or tube | 1.4 kg | **32 kg** |

So the tubes are the bar to begin with, and the truss is for where 94 g matter.

```
python3 sim/scripts/stereo/check_tubebar.py -v          # half a minute: does it fit, hold still and hold
python3 sim/scripts/stereo/tubebar_cad.py FOLDER        # the bar as a 3D design, and how to make it step by step
```

What came out here:

- **The cameras stand just halfway between the tubes.** A block that a camera warms
  pushes the tubes apart and bends, one way in front of the middle and the other way
  behind. Beside the back tube, where a cable has more room, a camera's own warmth
  would turn it by 0.34 px. Halfway it is 0.001.
- **Under the Pi is a hollow beam, not a floor.** Lifting one camera twists the
  middle block. A floor as thick as its walls would break at 0.3 kg, the beam takes 7.
- **It sags like any two tubes,** 0.44 px at the edge of the picture, but that rolls
  one camera against the other, which can be seen and is taken out.
- **One cable needs half a twist** here too. A straight power plug goes in.

## What else there is

From the first page of each of robu.in's two lists on 2026-12-23 (`parts.py`
has the links). The stereo cameras stop where this one starts to be
interesting, because their two eyes are 12 to 15 cm apart, and beyond them
come lidars at ten times the price and up:

| | price | weight | as its maker states it |
|---|---|---|---|
| ZED 2i | ₹96,599 | 229 g | < 7% up to 30 m |
| OAK-D Long Range | ₹1,00,999 | 415 g | < 8% at 27.6 m |
| Livox Mid-360S, lidar | ₹1,25,611 | | 40 m |
| RoboSense E1R, lidar | ₹1,71,189 | | 75 m |
| RoboSense Fairy, lidar | ₹2,04,325 | < 350 g | 150 m, 0.5 cm |
| Hesai XT16, lidar | ₹5,04,819 | 800 g | 120 m, 1 cm |
| TF03-180, GRF-250, laser rangers | ₹28,998, ₹48,357 | 10.7 g (GRF-250) | 180 and 250 m, **one spot** |

At those stereo cameras' own furthest rated range this one is computed to be
off by 0.6%. A lidar is truer than any camera, and so is NODAR's stereo bar: 1 m
long, 3.4 kg, a computer of its own, 0.19 to 0.44 m at 100 m, not sold here. So
the claim that holds is *light, cheap and far*, not *the most accurate there
is*.

## How it keeps its calibration

At 100 m one metre of range is 95 microradians between the two cameras. Elias
et al. (2020) warmed a Pi camera v2.1 by some 35 K and saw it move by about
1,100. The bar holds 45. **So the bar was never going to be enough, and the
recalibration is the product.**

One pair of pictures fixes pitch and roll, and cannot fix yaw, which is the
one that is a range error: yaw looks exactly like a lens a little off centre.
Two things close it, and both run on the same solver (`bundle.py`):

- **walk**: five pairs a step apart, in any order of far and near things. Near
  points tell how far you walked, that measures the far points, and their
  disparity is compared with it. No target, no tape. No need to stop, but
  bright light, because nothing here undoes motion blur.
- **known**: one thing whose distance is known, by a laser ranger or a map.

### On real roads

39 drives of Argoverse 2 (`road_evidence.py`): the pairs of a few metres of
driving went through the same code, and the car's lidar judged the result on
the same matches read both ways. In pixels of a picture that is sharp to the
pixel, which is what carries over to another camera:

| error, px | as supplied | after 3 m | after 20 m |
|---|---|---|---|
| beyond 70 m: typical, rms, worst | 0.52, 0.92, 3.22 | **0.08, 0.15, 0.38** | **0.06, 0.13, 0.49** |
| 20 to 70 m: typical, rms, worst | 0.48, 0.67, 1.57 | 0.12, 0.18, 0.48 | 0.11, 0.16, 0.56 |
| drives the solver vouched for, of 39 | | 33 | 38 |

Not vouching is worth having: one of the six it held back after 3 m would have
been 2.6 px out.

Five steps with three rendered Module 2 pairs, each put together by hand,
calibrated on a chessboard and moved since: from 4.8, 2.4 and 1.1 px to
between 0.02 and 0.07, standing still for each pair or not.

`CALIBRATION_FLOOR_PX` = 0.15 is what every error above is quoted with. The
solver's own sigma is the noise's alone and is a quarter to a half of the
error left, so it is reported but never promised.

## The chessboard, once

Walking mends where the cameras point. A lens it takes nearly on trust, so a
new pair is shown a printed chessboard first. `live` starts with that when it
finds no calibration: it gives out the page to print, asks for two measures off
a steel rule, and then the phone shows and says aloud what to do next. It takes
each picture by itself when the board shows it something new and is not on its
way somewhere, and sees for itself which camera is the left one, whether one is
upside down and whether the rule was misread. After about twenty pictures it goes
on to the ranges, or after about forty with the board held at arm's length, which
is five minutes. `bench` works out the same from a folder of pictures.

**The board is not what was printed.** The usual way takes it for flat, and a
sheet that stands one millimetre proud in the middle, which nobody sees, then
puts the lenses 8 px out. So the board's own shape is solved along with them. 16
simulated pairs, taped on up to ten degrees crooked, each with a board of its own,
up to 3.9 mm from flat, twisted, and printed up to 0.3% too long or too short:

| px, typical and worst | taken for flat | its shape solved |
|---|---|---|
| the worse of the two lenses, over the picture | 13.7, 26.5 | **0.37, 1.24** |
| what is left at 100 m after walking | 0.10, 55 | **0.03, 0.08** |

**Nobody can hold it still, and card gives.** At arm's length a board sways by a
few millimetres and trembles, while the camera reads its picture out line after
line; and held by its other edge it is bent another way. So how it was moving and
how it was bent are solved for as well, view by view. Eight more pairs, shown the
board like that: 0.39 px typical and 1.54 worst, 0.05 and 0.12 after walking.

On photographs of a real board, the 13 pairs that come with OpenCV, a fifth of
the corners was held back. They are missed by 0.092 px, and by 0.146 if the board
is taken for flat and still. It comes out half a millimetre from flat, and of the
same shape from either half of the pictures.

**It says when it has not seen enough.** Where the adjustment knew both lenses to
0.7 px over the picture, 209 of 210 walks ended under 0.15 px and the other one at
0.158. Where it knew less, 6 of 110 did not. So the guide goes round again until
both are known to that.

## Live, as you point it

```
sudo apt install python3-picamera2 python3-opencv       # on the Pi, once
cd sim && python3 -m stereo.field live
```

**Before there is a camera**, on any computer that has Python:

```
pip install opencv-python
cd sim && python3 -m stereo.field example walk0
python3 -m stereo.field live --from walk0 --rig walk0/rig.json
```

![The page on a phone, before and after walking](example.jpg)

`example` takes half a minute to draw a walk nobody took: a field of painted boards, a
wall straight ahead that is 100 m away, and a camera that has moved since it was
calibrated. On the page the wall is some 83 m away, give or take 13. "Recalibrate by walking"
works it out from the six pairs in some ten seconds, and from then on the wall is where
it is: 95.5 to 100 m away as the camera goes to and fro, give or take 1.5. `live --from`
plays any pairs taken before in the same way.

It prints an address to open on a phone. The page has the picture with ranges on
it, the range of whatever is under the cross with the error it states, and up to
six things pinned and followed, each with how far it is from the one before.
Closer is up to eight times, cut from the full-size picture. Walking five steps
is a button on it.

Nearly all the time of `measure` goes into pixels nobody asked about, so
`quick.py` looks at the whole view roughly and at the places that are asked for
exactly, in the pictures as they were taken. A look takes 0.1 s and each place
asked for 0.04 s, on one core of the computer this was written on. **It has not
been timed on a Pi, or run with real cameras.** It has been run through what a Pi
runs between the two, Picamera2 0.3.39 and libcamera 0.7.0, with two pretend
cameras at the far end: the board, the walk, the ranges, a cable pulled and put back
(`scripts/stereo/pretend`).

| a finger on | answered | what is said of it |
|---|---|---|
| anything, rendered | 84% | 1 in 120 is something that is not there; 96% within twice the error stated |
| a post 6 to 25 pixels wide | 81% | 84% are the post; the windows alone say 33%, and else the wall behind |
| a road, where the lidar's points lie smooth | 86% | 90% are what the lidar has at that very point, 3% are nothing it has near |

The road is 600 places on ten of the drives above.

**By itself, and where there is no Wi-Fi.** Once, on the Pi, in `sim`:

```
sudo tee /etc/systemd/system/camera.service > /dev/null <<EOF
[Unit]
Description=Stereo camera

[Service]
User=$USER
WorkingDirectory=$PWD
ExecStartPre=+/sbin/ip route replace 239.255.255.250 dev lo
ExecStart=/usr/bin/python3 -m stereo.field live
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl enable --now camera

sudo nmcli connection add type wifi ifname wlan0 con-name camera ssid camera mode ap wifi.band bg \
    wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp wifi-sec.pmf disable \
    wifi-sec.psk "eight letters or more" ipv4.method shared ipv4.addresses 10.42.0.1/24 ipv6.method disabled \
    autoconnect yes connection.autoconnect-priority -1
```

From then on it is there whenever it has power. If it finds no Wi-Fi it knows as
it starts, it makes one of its own, called `camera`: join that with the phone and
open `http://10.42.0.1:8000`. The phone will say that this Wi-Fi has no internet.
Stay on it, and turn mobile data off if the page does not come. What is wrong with
the cameras, a loose cable say, is said on the page. `sudo systemctl stop camera`
gives them back to the other commands.

The `ExecStartPre` line is for the two cameras. libcamera keeps them in step by
messages that travel over whatever network there is, and the Pi's own Wi-Fi does not
carry them; this keeps them inside the Pi. It also keeps them from a second such
camera on the same Wi-Fi: in the rehearsal two of them put each other out of step,
and one was left with a quarter of its pictures.

`pmf disable` keeps it to WPA2. NetworkManager offers WPA3 as well unless told not
to, and some iPhones then do not join. A Pi that has never been on a Wi-Fi has its
radio off until `raspi-config` has been told the country. `systemd-analyze verify`
and `nmcli --offline` have nothing against the two commands, but they have not been
run on a Pi.

**It says when the cameras have moved.** A nod and a roll show up and down in
the picture, where nothing else can. A turn sideways is the one that spoils the
range and cannot be seen, so it is taken to be as large as the other two
together, and every error stated grows by that. Of the movements `drift.py`
expects, that is one sigma: 67 in 100 are inside it.

## From a program of your own

The camera answers programs as it answers the phone. For Python there is one file to
copy, which needs nothing installed, and which the camera hands out itself:

```
curl -O http://raspberrypi.local:8000/stereo_camera.py
python3 stereo_camera.py raspberrypi.local              # how far what is in the middle is, again and again
```

```python
from stereo_camera import Camera

camera = Camera("raspberrypi.local")
for look in camera:                                     # the latest each time
    if look.points:
        near = min(look.points, key=lambda p: p.range)
        print("the nearest is %.1f m away, give or take %.1f" % (near.range, near.error))
```

And for a program that finds things in pictures, how far away is what it found:

```python
look = camera.look()
with open("now.jpg", "wb") as f:
    f.write(look.picture())
thing = look.at(812, 640)                               # what is at that pixel of that picture
```

A point has its pixel (`u`, `v`), where it is in metres from the left lens (`x` to the
right, `y` down, `z` forward), its `range` and the `error` of that, one sigma, and what
it is `beyond`, which is all there is for something too far off. `look.age` is how long
ago the pictures were taken: 0.2 to 0.35 s on the computer this was written on, and not
known yet on a Pi. A look whose picture was asked for is kept, so a program may take
its time over it. With `live --from walk0` all this can be written before there is a
camera.

In any other language it is four questions:

| | |
|---|---|
| `GET /ranges?after=ID` | JSON: the latest look, or the first after that one: `id`, `age`, `points`, the picture's `size` and focal length `f` in pixels, whether the cameras have `moved` since they were calibrated, and how the `walk` goes |
| `GET /range?id=ID&u=812&v=640` | JSON: `point`, what is at that pixel, `null` where there is nothing to measure by. Without `u` and `v` the middle, without `id` the latest look |
| `GET /picture.jpg?id=ID` | the left picture, grey, straight as the points have it |
| `POST /walk` | the button: six pairs in the next four seconds, a good step apart |

What is wrong comes as status 503, or 404 for a look that is gone, with `trouble`
saying what in words.

**On a robot with ROS 2**, on whichever of its computers has ROS, with nothing changed
on the camera:

```
curl -O http://raspberrypi.local:8000/stereo_camera.py -O http://raspberrypi.local:8000/stereo_camera_ros.py
python3 stereo_camera_ros.py --ros-args -p host:=raspberrypi.local
```

It sends `points` (PointCloud2: x, y, z and the error), `image_rect/compressed` and
`camera_info`, all with the time the pictures were taken. When the service `walk` is
called and the robot then moves on by six good steps, it calibrates itself. It has been
tried in ROS 2 Jazzy: what arrives is what the camera measured, and ROS's own decoder
takes the pictures.

## What went wrong on the way, and what caught it

Each of these passed something before it failed something better:

- **A solver told its lenses are perfect was sure of a yaw that was wrong**, by
  nine of its own sigmas. The lens is in the solution now, with priors.
- **OpenCV's bicubic moves a picture by up to 0.04 px**, the same way for a
  whole wall. At 100 m that is 30 cm nobody would have seen. Lanczos reads
  everything now.
- **The black wedges a straightened picture has matched each other**,
  beautifully, at a range that means nothing.
- **Walking without stopping left 0.4 to 1.8 px**, because a rolling shutter
  takes each line from another place. The turn and the travel within a
  picture are six more unknowns a frame, and it now does as well as standing
  still.
- **Clouds outvoted the street.** They drift together and are most of the
  corners in many a view. A point now votes by how well its range is known.
- **A truck that filled the picture was the ground**, and slow traffic far off
  passed every test between two pictures. The vote is taken twice, the second
  time without the shift every range shares, and then each point is judged
  over its whole track.
- **A lens nobody had calibrated came out "good to 0.12 px"** and was 0.6 out.
  The tool now refuses a camera that is further from its bench calibration
  than drifting can take it.
- **A finger on a post read the wall behind it**, two times in three. A window
  holds both, and the wall has more in it to match. Stood in the rendered places
  on purpose, after 1,200 taps on them had found hardly one wrong.
- **Cameras knocked three pixels out or more said nothing was wrong.** Every match
  was thrown away for being off its row, and no matches are no evidence. How far
  the rows are out is found on the small picture first now.
- **The ground was read a few pixels below the finger**, where there was something
  to match. From hand height 100 m off, that was 119 m read as 89.
- **A chessboard a millimetre from flat put the lenses 8 px out**, and no walk
  mends a lens. It had passed every check, because every rendered board was flat.
- **The guide would have asked to hold the board still for ever.** It had been
  rehearsed with boards that hung in the air. At arm's length nobody of four was
  done after 3,000 looks. And a board that gave by half a millimetre from one view to
  the next was refused eleven times in twelve.
- **The walk vouched for lenses it cannot mend.** It has no number for how tall a
  pixel is. With that left free on the bench, 15 walks of 48 ended over 0.15 px and 14
  of those were called good. A sinking board and tall pixels look alike to a rolling
  shutter, so pixels are held square, which on real photographs they are to 0.04%.
- **A Camera Module 3 left alone is focused a metre off**, and a point 100 m away is
  then a disc nine pixels wide. Found in libcamera's source, before anyone had
  pointed one anywhere.
- **Outdoors the two cameras would never have been in step**, and indoors it would
  have waited 100 s before it said a word: the messages that do it had no way to go,
  and libcamera calls two cameras in step only after a thousand pictures. A loose
  cable would have stopped everything without a word. The stand-in the checks had for
  the cameras was in step at once and never stopped, so it could not have shown any of
  this. Reading libcamera did, and it now goes wrong as the real one does.
- **A finger on the board's edge** did not stop it being found, one time in four. The
  corners under it were guessed, up to 20 px out. The ones that far from what all the
  others say are left out now.
- **A hand over one lens stopped the live view**: nothing matched, and the largest of
  nothing is an error.
- **JPEG matches itself.** Its squares lie in the same places in both pictures, so
  a bland road reads as 8 or 16 pixels. Found on Argoverse's footage; ours is PNG.
- **Six short 3 mm rods were missing from the parts list**: the weight of the
  rods against their volume caught it.

## What this does not do

- **The error of the ground.** A level surface seen from hand height leans so
  much that a match on it is good to 0.17 px and not 0.04 (0.08 with the true
  lean): the slope comes from the half-size map. `quick.py` says each match of
  where its edges are, which is a quarter of the error close by, and `measure`
  does not yet.
- **A near thing that swings**, a traffic light on its cable, can set the scale
  if it is most of what is near. It is the worst drive in the table, at dusk
  with the road all but black; without the lights it is right to 0.1 px.
- **With a rolling shutter the error left is about twice what the solver
  says.** Two pairs a thirtieth of a second apart at each stop would measure the
  swing instead of guessing it.
- **Dark, fog, bare walls, still water**: it is a camera.
- **A depth for every pixel.** A look has some two hundred points, where there was
  something to match, and any other place that is asked about. That is for measuring.
  It is not for keeping a machine from running into people.
- **Long level edges**, a roof line, a sill, a cable, look the same all along
  their row. Most are left alone, but on the road they are what is left of the
  answers that are wrong.
- **Speed.** A walk takes about a minute to solve at full size on one laptop
  core.

## What to measure first

A bar, two of the same camera, an afternoon. The bar with two tubes is the quickest
that is good enough to keep. The aluminium profile will do if it stays the same way
up: the sun then moves it by 0.8 m at 100 m, less than the walk leaves. Wood and
plastic pipe will not do, not even for an afternoon. Both runs of
Camera Module 2 are in the shops at once until about January 2027, with
different sensors (IMX219 and IMX355, Raspberry Pi's PCN 62): **a pair must be
two of the same**, and a mixed one is refused. Two Camera Module 3 will do for
this too. They are set to far away and left there; the camera to build has no
motor on its lens that could move it.

1. `python3 -m stereo.field live`, and do what the phone says: the board first,
   then outside and five steps, then a finger on something 50 to 100 m away whose
   distance is on a map. It either lands within the error it states or it does not.
2. `sharp` on any detailed view (`capture` takes one): is the camera good to 1 m or
   to 2 m at 100 m?
3. `drift` for an hour from cold: how far the pair moves per degree. `drift.py`'s
   prior is a guess until then.

### With two cameras you already have

Any two cameras of one kind that are fixed to each other will do to try the part that
matters, whatever takes their pictures and however close together they are. Save each
pair as `0000_L.png` and `0000_R.png`, the next as `0001_L.png` and so on, the way they
come off the sensors: not straightened, not cropped, and not JPEG. Cameras that can focus
are set to far away first and left there (`LensPosition` 0 for Camera Module 3).

1. In a folder `board`, twenty pairs of the chessboard
   (`python3 -m stereo.field board board.pdf` writes it). The cameras stay where they are
   and the board moves, leant on something for each. It fills a third to three quarters
   of the picture, leans another way each time and gets into every corner of both.
2. In a folder `walk`, outside, six pairs, each a good step nearer to a place with things
   near and far. **Set the cameras down for each**, on a stool or a wall: then it does not
   matter if the two pictures are not taken at the same moment.

Then, on any computer that has Python and OpenCV, with both lengths off a steel rule:

```
python3 -m stereo.field bench board --square 33 --baseline 150 --out rig.json        # in mm
python3 -m stereo.field walk walk --rig rig.json --out rig.json
python3 -m stereo.field live --from walk --rig rig.json                              # and a finger on something whose distance is known
```

Cameras close together state a larger error, 7 to 10 m at 100 m for 15 cm apart, and the
question is the same: is the true distance inside it? `scripts/stereo/any_pair.py` has
tried this with drawn Camera Module 3, 6, 15 and 25 cm apart. The walk brought them from
2.7, 3.4 and 9.4 px out at 100 m to 0.04 and less, and 95 in 100 of the ranges were
within the error stated. On drawings a match is easier than it will be on a street.

## The files

- `parts.py`: prices, weights, optics, and what is on sale. Facts, dated.
- `budget.py`: every term of the error, in the units it happens in.
- `design.py`, `chosen.py`: how a camera is chosen, and the one that was.
- `firstbar.py`, `printed.py`: the first bar, joint by joint, and the plates,
  brackets and stands printed for it.
- `bars.py`, `tubebar.py`: what a plain bar would do instead, and the bar with two tubes.
- `rig.py`: two lenses, where they are, and 21 numbers for what has moved.
- `match.py`: the same point in both pictures.
- `quick.py`: the same, fast enough to look through, and what is under a finger.
- `tracks.py`: the same point from one pair to the next.
- `bundle.py`: from tracks to the 21 numbers.
- `drift.py`: what can have moved, as a prior.
- `field/`: live with its page, the board and the guide that gets it shown, and
  capture, bench, walk, known, measure, sharp and drift by themselves; `example.py`,
  the walk nobody took; and `stereo_camera.py` and `stereo_camera_ros.py`, which are
  for other computers to copy.
- `scene.py`: the renderer all of it is tried on.
- `camera.png`: the bar as the frame model has it, by `scripts/stereo/draw_camera.py`.
- `example.jpg`: the page, by `scripts/stereo/draw_example.js`.
- `firstbar.png`: the first bar's 3D design, as `scripts/stereo/firstbar_cad.py`
  writes it. The words of its build guide are in `firstbar_guide.py` there.
  `tubebar.png`, `tubebar_cad.py` and `tubebar_guide.py` are the same for the other bar.

`scripts/stereo/pretend/` has two cameras that are not there, for libcamera to be
built with, and `rehearse.py`, which takes `field/` through all that can go wrong with
them. Building it takes ten minutes and Linux, so it is not one of the checks.

`scripts/stereo/any_pair.py` tries the commands of a computer on pictures of a pair that
somebody already has. `scripts/stereo/road_evidence.py` fetches its footage. **It is licensed for
non-commercial use (CC BY-NC-SA 4.0)**: evidence for deciding what to build.
Neither it nor pictures made from it belong in a product, an advertisement or
this repository.
