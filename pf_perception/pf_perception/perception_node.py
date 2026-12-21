"""Perception node: RGB-D camera -> YOLO26-pose + BoT-SORT -> people in 3D (map frame) -> the target person.

Subscribes:  ~/image, ~/depth, ~/camera_info (remapped to the robot's RGB-D camera), tf
Publishes:   /person_follower/target       geometry_msgs/PointStamped   the target person, map frame
             /person_follower/detections   vision_msgs/Detection3DArray every tracked person, map frame
             /person_follower/markers      visualization_msgs/MarkerArray  for RViz
             /person_follower/debug_image  sensor_msgs/Image            annotated camera image
             /person_follower/status       std_msgs/String (JSON)       target id, timing, events
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import rclpy
import message_filters
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PointStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from pf_perception.draw import annotate, banner_text
from pf_perception.geometry import backproject, person_depth
from pf_perception.gesture import raised_hand
from pf_perception.target import Person, TargetSelector

class PerceptionNode(Node):
    def __init__(self):
        super().__init__("pf_perception")
        share = get_package_share_directory("pf_perception")
        defaults = {
            "model": os.path.expanduser("~/pf_models/yolo26s-pose.pt"),
            "device": "",                       # "" = GPU if available, "cpu", or "0"
            "imgsz": 640,
            "confidence": 0.1,                  # YOLO threshold; the tracker applies its own thresholds
            "tracker": os.path.join(share, "config", "botsort.yaml"),
            "map_frame": "map",
            "registration_mode": "auto",        # gesture | closest | auto (gesture, then closest after a while)
            "gesture_hold_s": 1.0,
            "fallback_after_s": 8.0,
            "register_max_distance": 4.0,
            "reacquire_radius": 1.0,
            "walk_speed": 0.8,
            "max_speed": 2.0,
        }
        for k, v in defaults.items():
            self.declare_parameter(k, v)
        p = lambda k: self.get_parameter(k).value

        from ultralytics import YOLO                     # imported here: it is slow to load
        model_path = os.path.expanduser(p("model"))
        if not os.path.exists(model_path):                # let Ultralytics download the weights by name
            model_path = os.path.basename(model_path)
        self.model = YOLO(model_path)
        self.device, self.imgsz, self.conf = p("device") or None, p("imgsz"), p("confidence")
        self.tracker_cfg, self.map_frame = p("tracker"), p("map_frame")
        self.selector = TargetSelector(p("registration_mode"), p("gesture_hold_s"), p("fallback_after_s"),
                                       p("register_max_distance"), p("reacquire_radius"), p("walk_speed"),
                                       p("max_speed"))
        self.K = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(CameraInfo, "~/camera_info", self.on_info, qos_profile_sensor_data)
        rgb = message_filters.Subscriber(self, Image, "~/image", qos_profile=qos_profile_sensor_data)
        depth = message_filters.Subscriber(self, Image, "~/depth", qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([rgb, depth], queue_size=2, slop=0.05)
        self.sync.registerCallback(self.on_frame)

        self.pub_target = self.create_publisher(PointStamped, "/person_follower/target", 10)
        self.pub_dets = self.create_publisher(Detection3DArray, "/person_follower/detections", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/person_follower/markers", 10)
        self.pub_debug = self.create_publisher(Image, "/person_follower/debug_image", 2)
        self.pub_status = self.create_publisher(String, "/person_follower/status", 10)
        self.get_logger().info(f"perception ready (registration: {p('registration_mode')})")

    def on_info(self, msg):
        self.K = np.array(msg.k).reshape(3, 3)

    def camera_to_map(self, header):
        """camera -> map transform at the image time, or the latest one if that time is not available."""
        for stamp in (Time.from_msg(header.stamp), Time()):
            try:
                return self.tf_buffer.lookup_transform(self.map_frame, header.frame_id, stamp)
            except Exception:
                continue
        self.get_logger().warn(f"no transform {self.map_frame} <- {header.frame_id}", throttle_duration_sec=5.0)
        return None

    # ------------------------------------------------------------------ main callback
    def on_frame(self, rgb_msg, depth_msg):
        if self.K is None:
            return
        t_start = time.time()
        rgb = np.frombuffer(bytes(rgb_msg.data), np.uint8).reshape(rgb_msg.height, rgb_msg.width, -1)[..., :3]
        depth = np.frombuffer(bytes(depth_msg.data), np.float32).reshape(depth_msg.height, depth_msg.width)
        res = self.model.track(rgb, persist=True, tracker=self.tracker_cfg, classes=[0], conf=self.conf,
                               imgsz=self.imgsz, device=self.device, verbose=False)[0]
        t_model = time.time() - t_start

        tf = self.camera_to_map(rgb_msg.header)
        people, keypoints = {}, {}
        if res.boxes.id is not None and tf is not None:
            kps = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else None
            kcs = res.keypoints.conf.cpu().numpy() if res.keypoints is not None and res.keypoints.conf is not None else None
            for i, (box, tid) in enumerate(zip(res.boxes.xyxy.cpu().numpy(), res.boxes.id.cpu().numpy().astype(int))):
                z = person_depth(box, depth)
                if z is None:
                    continue
                pt = PointStamped()
                pt.header = rgb_msg.header
                pt.point.x, pt.point.y, pt.point.z = backproject((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, z, self.K)
                q = do_transform_point(pt, tf).point
                raised = kps is not None and kcs is not None and raised_hand(kps[i], kcs[i])
                people[tid] = Person(box=box, xy=np.array([q.x, q.y]), distance=z, raised_hand=raised)
                if kps is not None:
                    keypoints[tid] = (kps[i], kcs[i] if kcs is not None else np.ones(17))

        t_now = self.get_clock().now().nanoseconds * 1e-9
        target_id, target_xy, events = self.selector.update(t_now, people, rgb_msg.width)
        for e in events:
            self.get_logger().info(e)

        stamp = rgb_msg.header.stamp
        if target_xy is not None:
            msg = PointStamped()
            msg.header.stamp, msg.header.frame_id = stamp, self.map_frame
            msg.point.x, msg.point.y = float(target_xy[0]), float(target_xy[1])
            self.pub_target.publish(msg)
        self.publish_detections(stamp, people)
        self.publish_markers(stamp, people, target_id)
        self.publish_debug(rgb, rgb_msg.header, people, keypoints, target_id, t_now, target_xy is not None)
        self.pub_status.publish(String(data=json.dumps({
            "target_id": None if target_id is None else int(target_id), "target_seen": target_xy is not None,
            "registered_by": self.selector.registered_by, "people": len(people),
            "model_ms": round(1000 * t_model, 1), "total_ms": round(1000 * (time.time() - t_start), 1),
            "events": events})))

    # ------------------------------------------------------------------ outputs
    def publish_detections(self, stamp, people):
        arr = Detection3DArray()
        arr.header.stamp, arr.header.frame_id = stamp, self.map_frame
        for tid, p in people.items():
            d = Detection3D()
            d.header = arr.header
            d.id = str(tid)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id, hyp.hypothesis.score = "person", 1.0
            hyp.pose.pose.position.x, hyp.pose.pose.position.y, hyp.pose.pose.position.z = float(p.xy[0]), float(p.xy[1]), 0.85
            hyp.pose.pose.orientation.w = 1.0
            d.results.append(hyp)
            d.bbox.center = hyp.pose.pose
            d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = 0.5, 0.5, 1.7
            arr.detections.append(d)
        self.pub_dets.publish(arr)

    def publish_markers(self, stamp, people, target_id):
        markers = MarkerArray()
        clear = Marker(); clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        for k, (tid, p) in enumerate(people.items()):
            is_target = tid == target_id
            for kind, mid in [(Marker.CYLINDER, 2 * k), (Marker.TEXT_VIEW_FACING, 2 * k + 1)]:
                m = Marker()
                m.header.stamp, m.header.frame_id = stamp, self.map_frame
                m.ns, m.id, m.type, m.action = "people", mid, kind, Marker.ADD
                m.pose.position.x, m.pose.position.y = float(p.xy[0]), float(p.xy[1])
                m.pose.orientation.w = 1.0
                if kind == Marker.CYLINDER:
                    m.pose.position.z = 0.85
                    m.scale.x = m.scale.y = 0.45; m.scale.z = 1.7
                    m.color.r, m.color.g, m.color.b, m.color.a = (0.9, 0.1, 0.1, 0.8) if is_target else (0.1, 0.7, 0.2, 0.6)
                else:
                    m.pose.position.z = 2.0
                    m.scale.z = 0.3
                    m.color.r = m.color.g = m.color.b = m.color.a = 1.0
                    m.text = f"TARGET ({tid})" if is_target else str(tid)
                markers.markers.append(m)
        self.pub_markers.publish(markers)

    def publish_debug(self, rgb, header, people, keypoints, target_id, t, target_visible):
        img = annotate(rgb, people, keypoints, target_id, banner_text(self.selector, t, target_visible))
        msg = Image()
        msg.header, msg.height, msg.width, msg.encoding = header, img.shape[0], img.shape[1], "rgb8"
        msg.step, msg.data = img.shape[1] * 3, img.tobytes()
        self.pub_debug.publish(msg)


def main():
    rclpy.init()
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
