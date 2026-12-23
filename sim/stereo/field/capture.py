"""Take pairs on a Raspberry Pi with two cameras (Pi 5, or a Compute Module).

NOT YET RUN ON HARDWARE.  It has been run through Picamera2 0.3.39 and
libcamera 0.7.0 as they are, over two cameras that are not there
(scripts/stereo/pretend/rehearse.py).

THE TWO CAMERAS HAVE TO LOOK AT THE SAME MOMENT.  A hand turns the bar at
12 degrees a second in passing; a hundredth of a second between the two
pictures is then two milliradians, which at 100 m is twenty metres.  Two of
the same camera on one Pi can be kept in step by software to some tens of
microseconds (libcamera's SyncMode), so that is asked for, every pair is
checked, and one further apart than TOGETHER_S is taken again.

THEY KEEP IN STEP BY MESSAGES OVER THE NETWORK, on one Pi too: the one sends
word of its pictures to a multicast address, and the other listens there
(libcamera's sync.cpp).  With no network, or none but the Wi-Fi a Pi makes
itself, there is no way there and they never fall into step; and two such
pairs on one Wi-Fi listen to each other.  So a message is tried first, and
README.md has the route that keeps them inside the Pi.  Whether they are in
step is read off the pictures' own times: libcamera says so itself only after
a thousand pictures.

The exposure is found by the left camera and then given to both and held, so
the two pictures are equally bright and a match compares like with like.  For
looking about (hold=False, live.py) the left one goes on finding it and the
right one is told a picture later.  It is asked to be short: nothing
downstream undoes motion blur.  That the shutter rolls does not matter,
bundle.py knows.  Greyscale is the sensor's own Y plane: no colour, no
sharpening asked for.

A CAMERA THAT CAN FOCUS IS SET TO FAR AWAY, and left there: its calibration
would move with it.  Left alone, a Camera Module 3 is focused a metre off
(libcamera's imx708.json), and a point 100 m away is a disc nine pixels wide.

A CABLE WORKS LOOSE when it is carried about, and Picamera2 waits for the next
picture for ever.  So a camera that has sent none for STUCK_S is said to have
stopped, and both are begun afresh for the next pair.
"""
import socket
import time

from . import pairs

TOGETHER_S = 200e-6       # 0.06 px at Camera Module 2's half size and 12 degrees a second
FPS = 10.0                # both cameras, held; the full-size Camera Module 2 manages 21
GROUP = "239.255.255.250"             # where sync.cpp sends word of every thirtieth picture
WORD_S = 30 / FPS         # so often; between two the clocks of the two cameras part by themselves
STUCK_S = 5.0             # fifty pictures
NOWHERE = ("the two cameras keep in step by messages over the network, and here those get nowhere.  "
           "sudo ip route add %s dev lo  keeps them on the Pi" % GROUP)


def _cpu_temperature():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) / 1000.0
    except OSError:
        return None


def silent(connectors):
    return RuntimeError("nothing comes from the camera on connector %d.  Switch it off and look at both ends of its cable" % connectors[0]
                        if len(connectors) == 1 else "nothing comes from either camera.  Switch it off and look at both ends of both cables")


def heard():
    """Whether a message to GROUP comes back, sent and listened for the way
    sync.cpp does it."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as there, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as here:
        try:
            there.bind(("", 0))
            there.settimeout(1.0)
            there.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton(GROUP) + socket.inet_aton("0.0.0.0"))
            here.sendto(b"?", (GROUP, there.getsockname()[1]))
            return there.recv(1) == b"?"
        except OSError:
            return False


class Cameras:
    """Both cameras, running, with one exposure between them."""

    def __init__(self, left=0, right=1, size=None, settle_s=2.0, hold=True, shrink=1):
        """size: px, (across, down); without it the sensor's own, divided by
        `shrink`."""
        self.numbers, self.size, self.shrink, self.settle_s, self.hold = (left, right), size and tuple(size), shrink, settle_s, hold
        self.cams = []
        self.open()

    def open(self):
        try:
            from picamera2 import Picamera2
        except ImportError:
            raise RuntimeError("Picamera2 is not here.  On a Raspberry Pi, sudo apt install python3-picamera2 brings it")
        info = Picamera2.global_camera_info()
        if len(info) < 2:
            raise RuntimeError("%d of the two cameras found.  Switch it off and look at both ends of both cables" % len(info))
        self.sensor, other = (info[k]["Model"] for k in self.numbers)
        if other != self.sensor:
            # Camera Module 2 changed from the IMX219 to the IMX355 in November 2026
            raise RuntimeError("the two cameras are different: %s and %s.  A pair has to be two of the same" % (self.sensor, other))
        if not heard():
            raise RuntimeError(NOWHERE)
        try:
            for k in self.numbers:
                try:
                    self.cams.append(Picamera2(k))
                except RuntimeError as e:
                    raise RuntimeError("the camera on connector %d will not open: %s.  Is another program using it?  The one that starts with the Pi "
                                       "is stopped by  sudo systemctl stop camera" % (k, e.__cause__ or e))
            self.start()
        except Exception:
            self.close()                                          # or they are taken when it is tried again
            raise

    def start(self):
        from libcamera import controls
        self.size = self.size or tuple(n // self.shrink for n in self.cams[0].sensor_resolution)
        if any("SyncMode" not in c.camera_controls for c in self.cams):
            raise RuntimeError("this libcamera cannot keep two cameras in step: update Raspberry Pi OS")
        role = controls.rpi.SyncModeEnum
        far = {"AfMode": controls.AfModeEnum.Manual, "LensPosition": 0.0} if "LensPosition" in self.cams[0].camera_controls else {}
        for c, mode in zip(self.cams, (role.Server, role.Client)):
            c.configure(c.create_still_configuration(main={"size": self.size, "format": "YUV420"}, buffer_count=4, controls={
                "Sharpness": 0.0, "NoiseReductionMode": 0, "FrameRate": FPS, "SyncMode": mode,
                "AeExposureMode": controls.AeExposureModeEnum.Short, **far}))
        self.readout_us = self.cams[0].camera_controls["FrameDurationLimits"][0]       # of the mode it is now in, whose lines take that long
        settled, none = time.monotonic() + self.settle_s, []
        for c, k in [*zip(self.cams, self.numbers)][::-1]:        # the one that follows has to be listening
            try:
                c.start()
            except RuntimeError:
                none.append(k)
        if none:
            raise silent(none)
        for r in self.together(5 * WORD_S)[0]:
            r.release()
        time.sleep(max(0.0, settled - time.monotonic()))
        m, = self.arrived([self.cams[0].capture_metadata(wait=False)])
        self.exposure = {"ExposureTime": m["ExposureTime"], "AnalogueGain": m["AnalogueGain"], "AeEnable": False}
        for c in self.cams[0 if self.hold else 1:]:
            c.set_controls(self.exposure)
        time.sleep(0.5)

    def arrived(self, jobs):
        """What each camera was asked for, the left one first, once it is
        there."""
        until, got, none = time.monotonic() + STUCK_S, [], []
        for c, k, j in zip(self.cams, self.numbers, jobs):
            try:
                got.append(c.wait(j, timeout=max(0.0, until - time.monotonic())))
            except TimeoutError:
                none.append(k)
        if none:
            self.close()
            raise silent(none)
        return got

    def together(self, within_s=WORD_S + 1.0):
        """(a picture of each, begun at the same moment; how much later the
        right one was, s).  Out of step they are brought back by the next word
        the one has of the other."""
        until = time.monotonic() + within_s
        while True:
            now = time.monotonic_ns()                             # the first picture of each begun after this
            got = self.arrived([c.capture_request(wait=False, flush=now) for c in self.cams])
            t = [r.get_metadata()["SensorTimestamp"] for r in got]
            late = (t[1] - t[0]) * 1e-9
            if abs(late) < TOGETHER_S:
                return got, late
            for r in got:
                r.release()
            if time.monotonic() > until:
                raise RuntimeError("the two cameras are %.1f ms apart and stay there" % (1e3 * abs(late)) if heard() else NOWHERE)

    def pair(self):
        """(left, right, meta)"""
        if not self.cams:                                         # one of them had stopped
            self.open()
        got, late = self.together()
        meta = [r.get_metadata() for r in got]
        taken = {k: meta[0][k] for k in ("ExposureTime", "AnalogueGain")}
        if not self.hold:
            self.cams[1].set_controls(dict(self.exposure, **taken))
        W, H = self.size
        ims = []
        for r in got:
            ims.append(r.make_array("main")[:H, :W].copy())       # the Y plane comes first
            r.release()
        ago = (time.monotonic_ns() - meta[0]["SensorTimestamp"]) * 1e-9            # it has been on its way for a while
        return ims[0], ims[1], dict(t=time.time() - ago, sensor=self.sensor, cameras=self.numbers, readout_us=self.readout_us,
                                    exposure_us=taken["ExposureTime"], gain=taken["AnalogueGain"], temp_L=meta[0].get("SensorTemperature"),
                                    temp_R=meta[1].get("SensorTemperature"), temp_cpu=_cpu_temperature(),
                                    apart_us=late * 1e6)

    def swap(self):
        """They turn out to be plugged in the other way round."""
        self.cams, self.numbers = self.cams[::-1], self.numbers[::-1]
        if not self.hold:
            self.cams[0].set_controls({"AeEnable": True})
            self.cams[1].set_controls(self.exposure)

    def close(self):
        cams, self.cams = self.cams, []
        for c in cams:
            c.cancel_all_and_flush()                              # Picamera2 asks for this where one has stopped
            c.close()


def take(folder, count, every_s=None, left=0, right=1, size=None, say=print):
    """`count` pairs into `folder`: one each time Enter is pressed, or one
    every `every_s` seconds."""
    cams = Cameras(left, right, size)
    try:
        for k in range(count):
            if every_s is None:
                input("pair %d of %d: press Enter " % (k + 1, count))
            t0 = time.time()
            L, R, meta = cams.pair()
            pairs.save(folder, k, L, R, meta)
            say("%04d  exposure %d us, right picture %+.0f us after the left" % (k, meta["exposure_us"], meta["apart_us"]))
            if every_s is not None and k + 1 < count:
                time.sleep(max(0.0, every_s - (time.time() - t0)))
    finally:
        cams.close()
