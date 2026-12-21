"""Follower node: a FOLLOW / LOST / SEARCH / STOP state machine that drives Nav2.

FOLLOW: navigate to a point `follow_distance` in front of the person, facing them (goals are re-sent as the
        person moves; Nav2 preempts the old goal). Close enough: stop and only turn to face them.
LOST:   navigate to where the person was last seen.
SEARCH: spin on the spot (Nav2 Spin behaviour) until `search_time` after the loss.
STOP:   stand still.

Subscribes:  /person_follower/target (PointStamped, map), tf (map -> base_link)
Uses:        Nav2 actions navigate_to_pose and spin
Publishes:   /person_follower/state (std_msgs/String)
"""
from __future__ import annotations

import math

import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import PointStamped, PoseStamped
from nav2_msgs.action import NavigateToPose, Spin
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))


class FollowerNode(Node):
    def __init__(self):
        super().__init__("pf_follower")
        for name, value in [("follow_distance", 1.2), ("lost_after", 1.0), ("search_time", 30.0),
                            ("resend_distance", 0.3), ("resend_period", 2.0), ("rate", 4.0)]:
            self.declare_parameter(name, value)
        p = lambda n: self.get_parameter(n).value
        self.d_follow, self.lost_after, self.search_time = p("follow_distance"), p("lost_after"), p("search_time")
        self.resend_d, self.resend_t = p("resend_distance"), p("resend_period")

        self.state = "WAIT"                  # WAIT until the target is first seen
        self.target = None                   # latest target position (x, y) in the map
        self.target_time = None
        self.last_goal, self.last_goal_time = None, None
        self.lost_since = None
        self.nav_handle, self.spin_handle = None, None
        self.nav_done = True
        self.spinning = False

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.spin = ActionClient(self, Spin, "spin")
        self.create_subscription(PointStamped, "/person_follower/target", self.on_target, 10)
        self.pub_state = self.create_publisher(String, "/person_follower/state", 10)
        self.create_timer(1.0 / p("rate"), self.step)
        self.get_logger().info("follower ready")

    # ------------------------------------------------------------------ inputs
    def on_target(self, msg):
        self.target = (msg.point.x, msg.point.y)
        self.target_time = self.get_clock().now()

    def robot_pose(self):
        try:
            t = self.tf_buffer.lookup_transform("map", "base_link", Time(), timeout=Duration(seconds=0.1))
        except Exception:
            return None
        return t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation)

    # ------------------------------------------------------------------ Nav2 actions
    def send_goal(self, x, y, yaw):
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id, ps.header.stamp = "map", self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        goal.pose = ps
        self.nav_done = False
        future = self.nav.send_goal_async(goal)
        future.add_done_callback(self._on_nav_accepted)
        self.last_goal, self.last_goal_time = (x, y), self.get_clock().now()

    def _on_nav_accepted(self, future):
        handle = future.result()
        if handle is None or not handle.accepted:
            self.nav_done = True
            return
        self.nav_handle = handle
        handle.get_result_async().add_done_callback(lambda f, h=handle: self._on_nav_result(h))

    def _on_nav_result(self, handle):
        if handle is self.nav_handle:            # ignore results of preempted goals
            self.nav_done = True

    def cancel_nav(self):
        if self.nav_handle is not None:
            self.nav_handle.cancel_goal_async()
            self.nav_handle = None
        self.nav_done, self.last_goal = True, None

    def start_spin(self, angle):
        goal = Spin.Goal()
        goal.target_yaw = float(angle)
        goal.time_allowance = Duration(seconds=20).to_msg()
        self.spinning = True
        self.spin.send_goal_async(goal).add_done_callback(self._on_spin_accepted)

    def _on_spin_accepted(self, future):
        handle = future.result()
        if handle is None or not handle.accepted:
            self.spinning = False
            return
        self.spin_handle = handle
        handle.get_result_async().add_done_callback(lambda f: setattr(self, "spinning", False))

    def cancel_spin(self):
        if self.spin_handle is not None and self.spinning:
            self.spin_handle.cancel_goal_async()
        self.spinning = False

    # ------------------------------------------------------------------ state machine
    def set_state(self, s):
        if s != self.state:
            self.get_logger().info(f"{self.state} -> {s}")
            self.state = s

    def step(self):
        now = self.get_clock().now()
        pose = self.robot_pose()
        seen = self.target_time is not None and (now - self.target_time).nanoseconds * 1e-9 < self.lost_after
        if pose is None:
            return

        if seen:
            if self.state in ("SEARCH", "STOP"):
                self.cancel_spin()
            self.set_state("FOLLOW")
            self.lost_since = None
            self.follow(pose)
        elif self.state == "FOLLOW":
            self.set_state("LOST")
            self.lost_since = now
            tx, ty = self.target                       # go to where the person was last seen
            self.send_goal(tx, ty, math.atan2(ty - pose[1], tx - pose[0]))
        elif self.state == "LOST":
            if self.nav_done:                          # arrived (or failed): look around
                self.set_state("SEARCH")
                tx, ty = self.target
                side = math.atan2(ty - pose[1], tx - pose[0]) - pose[2]
                self.start_spin(2 * math.pi if math.sin(side) >= 0 else -2 * math.pi)
        elif self.state == "SEARCH":
            if (now - self.lost_since).nanoseconds * 1e-9 > self.search_time and not self.spinning:
                self.set_state("STOP")
            elif not self.spinning:
                self.start_spin(2 * math.pi)
        self.pub_state.publish(String(data=self.state))

    def follow(self, pose):
        rx, ry, ryaw = pose
        tx, ty = self.target
        dist = math.hypot(tx - rx, ty - ry)
        face = math.atan2(ty - ry, tx - rx)
        if dist < self.d_follow + 0.25:                # close enough: stop driving, only keep facing the person
            if not self.nav_done:
                self.cancel_nav()
            bearing = math.atan2(math.sin(face - ryaw), math.cos(face - ryaw))
            if abs(bearing) > 0.6 and not self.spinning:
                self.start_spin(bearing)
            return
        gx, gy = tx - self.d_follow * math.cos(face), ty - self.d_follow * math.sin(face)
        stale = self.last_goal is None or self.nav_done or \
            (self.get_clock().now() - self.last_goal_time).nanoseconds * 1e-9 > self.resend_t
        moved = self.last_goal is not None and math.hypot(gx - self.last_goal[0], gy - self.last_goal[1]) > self.resend_d
        if stale or moved:
            self.send_goal(gx, gy, face)


def main():
    rclpy.init()
    node = FollowerNode()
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
