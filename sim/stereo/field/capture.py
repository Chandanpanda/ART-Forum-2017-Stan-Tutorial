"""Take pairs on a Raspberry Pi with two cameras (Pi 5, or a Compute Module).

NOT YET RUN ON HARDWARE.  Written against Picamera2 0.3.39's source;
everything after the pictures are on disk is tested, this file is not.

THE TWO CAMERAS HAVE TO LOOK AT THE SAME MOMENT.  A hand turns the bar at
12 degrees a second in passing; a hundredth of a second between the two
pictures is then two milliradians, which at 100 m is twenty metres.  Two of
the same camera on one Pi can be kept in step by software to some tens of
microseconds (libcamera's SyncMode), so that is asked for, every pair is
checked, and one further apart than TOGETHER_S is taken again.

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
"""
import time

from . import pairs

TOGETHER_S = 200e-6       # 0.06 px at Camera Module 2's half size and 12 degrees a second
FPS = 10.0                # both cameras, held; the full-size Camera Module 2 manages 21


def _cpu_temperature():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) / 1000.0
    except OSError:
        return None


class Cameras:
    """Both cameras, running, with one exposure between them."""

    def __init__(self, left=0, right=1, size=None, settle_s=2.0, hold=True, shrink=1):
        """size: px, (across, down); without it the sensor's own, divided by
        `shrink`."""
        try:
            from picamera2 import Picamera2
        except ImportError:
            raise RuntimeError("Picamera2 is not here.  On a Raspberry Pi, sudo apt install python3-picamera2 brings it")
        info = Picamera2.global_camera_info()
        if len(info) < 2:
            raise RuntimeError("%d of the two cameras found.  Switch it off and look at both ends of both cables" % len(info))
        self.sensor, self.hold, self.numbers = info[left]["Model"], hold, (left, right)
        if info[right]["Model"] != self.sensor:
            # Camera Module 2 changed from the IMX219 to the IMX355 in November 2026
            raise RuntimeError("the two cameras are different: %s and %s.  A pair has to be two of the same"
                               % (self.sensor, info[right]["Model"]))
        self.cams = []
        try:
            for k in (left, right):
                self.cams.append(Picamera2(k))
            self.start(size, settle_s, shrink)
        except Exception:
            self.close()                                          # or they are taken when it is tried again
            raise

    def start(self, size, settle_s, shrink):
        from libcamera import controls
        self.size = tuple(size or (n // shrink for n in self.cams[0].sensor_resolution))
        if any("SyncMode" not in c.camera_controls for c in self.cams):
            raise RuntimeError("this libcamera cannot keep two cameras in step: update Raspberry Pi OS")
        role = controls.rpi.SyncModeEnum
        far = {"AfMode": controls.AfModeEnum.Manual, "LensPosition": 0.0} if "LensPosition" in self.cams[0].camera_controls else {}
        for c, mode in zip(self.cams, (role.Server, role.Client)):
            c.configure(c.create_still_configuration(main={"size": self.size, "format": "YUV420"}, buffer_count=4, controls={
                "Sharpness": 0.0, "NoiseReductionMode": 0, "FrameRate": FPS, "SyncMode": mode,
                "AeExposureMode": controls.AeExposureModeEnum.Short, **far}))
        self.readout_us = self.cams[0].camera_controls["FrameDurationLimits"][0]       # of the mode it is now in, whose lines take that long
        for c in reversed(self.cams):                             # the one that follows has to be listening
            c.start()
        for r in [c.wait(j) for c, j in [(c, c.capture_sync_request(wait=False)) for c in self.cams]]:
            r.release()
        time.sleep(settle_s)
        m = self.cams[0].capture_metadata()
        self.exposure = {"ExposureTime": m["ExposureTime"], "AnalogueGain": m["AnalogueGain"], "AeEnable": False}
        for c in self.cams[0 if self.hold else 1:]:
            c.set_controls(self.exposure)
        time.sleep(0.5)

    def pair(self, tries=5):
        """(left, right, meta)"""
        for _ in range(tries):
            now = time.monotonic_ns()                             # the first frame of each begun after this
            jobs = [c.capture_request(wait=False, flush=now) for c in self.cams]
            got = [c.wait(j) for c, j in zip(self.cams, jobs)]
            meta = [r.get_metadata() for r in got]
            apart = (meta[1]["SensorTimestamp"] - meta[0]["SensorTimestamp"]) * 1e-9
            if abs(apart) < TOGETHER_S:
                break
            for r in got:
                r.release()
        else:
            raise RuntimeError("the two cameras are %.1f ms apart and stay there" % (1e3 * apart))
        taken = {k: meta[0][k] for k in ("ExposureTime", "AnalogueGain")}
        if not self.hold:
            self.cams[1].set_controls(dict(self.exposure, **taken))
        W, H = self.size
        ims = []
        for r in got:
            ims.append(r.make_array("main")[:H, :W].copy())       # the Y plane comes first
            r.release()
        return ims[0], ims[1], dict(t=time.time(), sensor=self.sensor, cameras=self.numbers, readout_us=self.readout_us,
                                    exposure_us=taken["ExposureTime"], gain=taken["AnalogueGain"], temp_L=meta[0].get("SensorTemperature"),
                                    temp_R=meta[1].get("SensorTemperature"), temp_cpu=_cpu_temperature(),
                                    apart_us=apart * 1e6)

    def swap(self):
        """They turn out to be plugged in the other way round."""
        self.cams, self.numbers = self.cams[::-1], self.numbers[::-1]
        if not self.hold:
            self.cams[0].set_controls({"AeEnable": True})
            self.cams[1].set_controls(self.exposure)

    def close(self):
        for c in self.cams:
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
