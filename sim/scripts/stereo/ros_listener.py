"""What a robot hears of stereo_camera_ros.py, for check_live: a line of JSON.

    ROS_PYTHON ros_listener.py SECONDS

Run by a Python that has ROS 2.  It listens to the three topics until it has
heard some of each, calls `walk`, and says what it heard.
"""
import json
import sys
import time

import rclpy
from sensor_msgs.msg import CameraInfo, CompressedImage, PointCloud2
from sensor_msgs_py import point_cloud2
from std_srvs.srv import Trigger

WANTED = 3


def main():
    rclpy.init()
    node = rclpy.create_node("listener")
    heard = dict(points=[], pictures=[], info=[])
    at = lambda m: (m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, m.header.frame_id)
    node.create_subscription(PointCloud2, "points", lambda m: heard["points"].append((*at(m), [
        [float(x) for x in p] for p in point_cloud2.read_points(m, ("x", "y", "z", "error"), skip_nans=True)])), 5)
    node.create_subscription(CompressedImage, "image_rect/compressed", lambda m: heard["pictures"].append((*at(m), m.format, bytes(m.data).hex())), 5)
    node.create_subscription(CameraInfo, "camera_info", lambda m: heard["info"].append((*at(m), m.width, m.height, list(m.k), list(m.p))), 5)
    until = time.monotonic() + float(sys.argv[1])
    while time.monotonic() < until and min(len(v) for v in heard.values()) < WANTED:
        rclpy.spin_once(node, timeout_sec=0.1)
    ask = node.create_client(Trigger, "walk")
    if ask.wait_for_service(timeout_sec=5.0):
        said = ask.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, said, timeout_sec=20.0)
        heard["walk"] = said.done() and [said.result().success, said.result().message]
    print(json.dumps(heard), flush=True)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
