"""The stereo camera as a ROS 2 node.

Copy this file and stereo_camera.py to any computer that has ROS 2 and is on
the camera's Wi-Fi.  Nothing changes on the camera.  It hands this out too:
http://raspberrypi.local:8000/stereo_camera_ros.py

    python3 stereo_camera_ros.py --ros-args -p host:=raspberrypi.local

    points                  sensor_msgs/PointCloud2      x, y, z and error, m: 1 sigma, along the line of sight
    image_rect/compressed   sensor_msgs/CompressedImage  the left picture, straight as the points have it
    camera_info             sensor_msgs/CameraInfo       of that picture
    walk                    std_srvs/Trigger             calibrate: the robot is to move on by a good step six times in four seconds

The three that belong to one look have one time, which is when its pictures were
taken.  They are in the frame `stereo_camera_optical` (-p frame:=...): x to the
right, y down, z forward, a camera's as ROS has it.  Where that is on the robot
is for you to say, here half a metre up and looking forward:

    ros2 run tf2_ros static_transform_publisher --z 0.5 --roll -1.5708 --yaw -1.5708 \\
        --frame-id base_link --child-frame-id stereo_camera_optical

The camera is asked while someone listens, and rests when nobody does.
"""
import struct
import time

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, CompressedImage, PointCloud2, PointField
from std_msgs.msg import Header
from std_srvs.srv import Trigger

from stereo_camera import Camera, Trouble

FIELDS = "x", "y", "z", "error"


class StereoCamera(Node):
    def __init__(self):
        super().__init__("stereo_camera")
        told = lambda name, default: self.declare_parameter(name, default).value
        self.camera, self.frame = Camera(told("host", "raspberrypi.local"), told("port", 8000)), told("frame", "stereo_camera_optical")
        self.points = self.create_publisher(PointCloud2, "points", 5)
        self.picture = self.create_publisher(CompressedImage, "image_rect/compressed", 5)
        self.info = self.create_publisher(CameraInfo, "camera_info", 5)
        self.create_service(Trigger, "walk", self.walk)
        self.said = ""

    def heard(self):
        return any(p.get_subscription_count() for p in (self.points, self.picture, self.info))

    def say(self, what):
        """Each thing once, until it is another."""
        if what and what != self.said:
            self.get_logger().warning(what)
        self.said = what

    def walk(self, request, answer):
        try:
            self.camera.walk()
            answer.success, answer.message = True, "move on by a good step six times in the next four seconds"
        except Trouble as e:
            answer.success, answer.message = False, str(e)
        return answer

    def look(self):
        """The camera's next look, sent on."""
        try:
            look = self.camera.look()
            jpeg = look.picture() if self.picture.get_subscription_count() else None
        except Trouble as e:
            self.say(str(e))
            time.sleep(1.0)
            return
        self.say("the walk: %s: %s" % (look.walk["state"], look.walk["why"]) if "why" in look.walk else
                 "it has not been walked with since it was calibrated, and the errors are large" if look.rough else
                 "the cameras have moved since they were calibrated, and the errors are larger for it" if look.moved else "")
        header = Header(stamp=(self.get_clock().now() - Duration(seconds=look.age)).to_msg(), frame_id=self.frame)
        n, step = len(look.points), 4 * len(FIELDS)
        self.points.publish(PointCloud2(
            header=header, height=1, width=n, point_step=step, row_step=n * step, is_bigendian=False, is_dense=True,
            fields=[PointField(name=k, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, k in enumerate(FIELDS)],
            data=struct.pack("<%df" % (n * len(FIELDS)), *(getattr(p, k) for p in look.points for k in FIELDS))))
        (W, H), f = look.size, look.f
        u, v = W / 2 - 0.5, H / 2 - 0.5                      # in ROS a pixel's middle is a whole number
        self.info.publish(CameraInfo(header=header, width=W, height=H, distortion_model="plumb_bob", d=[0.0] * 5,
                                     k=[f, 0.0, u, 0.0, f, v, 0.0, 0.0, 1.0], r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                                     p=[f, 0.0, u, 0.0, 0.0, f, v, 0.0, 0.0, 0.0, 1.0, 0.0]))
        if jpeg:
            self.picture.publish(CompressedImage(header=header, format="mono8; jpeg compressed ", data=jpeg))


def main():
    rclpy.init()
    node = StereoCamera()
    try:
        while rclpy.ok():
            if node.heard():
                node.look()
            rclpy.spin_once(node, timeout_sec=0.0 if node.heard() else 0.2)
    except (KeyboardInterrupt, Exception):
        if rclpy.ok():
            raise                                            # else it was only told to stop, in the middle of a look
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
