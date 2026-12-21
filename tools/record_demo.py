#!/usr/bin/env python3
"""Run one simulation scenario headless and record it (for the demo video and the results table).

    python3 tools/record_demo.py --scenario demo --out media/run_demo

Starts `ros2 launch pf_bringup sim.launch.py headless:=True`, records until the scenario's walk is over
(plus a few seconds), then shuts everything down. Writes:
    <out>/log.json          10 Hz: robot pose, follower state, target, every detected person, ground truth
    <out>/frames/*.jpg      annotated camera frames (/person_follower/debug_image), 5 per simulated second
    <out>/map.yaml, .pgm    a copy of the map the robot used (so the run can be rendered without ROS)
"""
import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

os.environ.setdefault("FASTDDS_BUILTIN_TRANSPORTS", "UDPv4")    # robust repeated launches (no stale shared memory)

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3DArray

from ament_index_python.packages import get_package_share_directory
from pf_bringup.scenarios import SCENARIOS


class Recorder(Node):
    def __init__(self, out: Path, frame_period=0.2):
        super().__init__("pf_recorder", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.out, self.frame_period = out, frame_period
        (out / "frames").mkdir(parents=True, exist_ok=True)
        self.state, self.status, self.target, self.people = "WAIT", {}, None, []
        self.rows, self.frames, self._last_frame_t = [], [], -1e9
        self.create_subscription(String, "/person_follower/state", lambda m: setattr(self, "state", m.data), 10)
        self.create_subscription(String, "/person_follower/status", lambda m: setattr(self, "status", json.loads(m.data)), 10)
        self.create_subscription(PointStamped, "/person_follower/target",
                                 lambda m: setattr(self, "target", (m.point.x, m.point.y)), 10)
        self.create_subscription(Detection3DArray, "/person_follower/detections", self.on_dets, 10)
        self.create_subscription(Image, "/person_follower/debug_image", self.on_image, 2)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(0.1, self.tick)

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_dets(self, m):
        self.people = [(d.id, d.bbox.center.position.x, d.bbox.center.position.y) for d in m.detections]

    def on_image(self, m):
        t = self.now_s()
        if t - self._last_frame_t < self.frame_period:
            return
        self._last_frame_t = t
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        name = f"{len(self.frames):05d}.jpg"
        cv2.imwrite(str(self.out / "frames" / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.frames.append((t, name))

    def tick(self):
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_link", Time())
        except Exception:
            return
        tr, q = tf.transform.translation, tf.transform.rotation
        self.rows.append(dict(
            t=self.now_s(), x=tr.x, y=tr.y, yaw=math.atan2(2 * q.w * q.z, 1 - 2 * q.z ** 2), state=self.state,
            target_id=self.status.get("target_id"), target_seen=bool(self.status.get("target_seen")),
            registered_by=self.status.get("registered_by"), model_ms=self.status.get("model_ms"),
            target=self.target, people=list(self.people)))


def stop(proc):
    for sig, wait in [(signal.SIGINT, 20), (signal.SIGKILL, 5)]:
        try:
            os.killpg(proc.pid, sig)
            proc.wait(wait)
            break
        except (subprocess.TimeoutExpired, ProcessLookupError):
            continue
    # Gazebo's server can outlive its launch file: make sure nothing is left
    subprocess.run("pkill -9 -x ruby; pkill -9 -f 'gz sim'", shell=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="demo", choices=list(SCENARIOS))
    ap.add_argument("--out", default="media/run_demo")
    ap.add_argument("--device", default="", help="YOLO device: '' (GPU if available) or cpu")
    ap.add_argument("--extra", type=float, default=8.0, help="seconds to keep recording after the walk ends")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    maps = Path(get_package_share_directory("nav2_bringup")) / "maps"
    shutil.copy(maps / "depot.pgm", out / "depot.pgm")
    (out / "map.yaml").write_text((maps / "depot.yaml").read_text())

    log = open(out / "launch.log", "w")
    cmd = ["ros2", "launch", "pf_bringup", "sim.launch.py", f"scenario:={args.scenario}", "headless:=True"]
    if args.device:                                   # ros2 launch rejects an empty "device:="
        cmd.append(f"device:={args.device}")
    launch = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rclpy.init()
    rec = Recorder(out)
    walkers = SCENARIOS[args.scenario]
    end = max(w.end_time for w in walkers) + args.extra
    t_wall = time.time()
    try:
        while rclpy.ok():
            rclpy.spin_once(rec, timeout_sec=0.1)
            if rec.rows and rec.rows[-1]["t"] > end:
                break
            if time.time() - t_wall > 900:
                print("wall-clock timeout")
                break
    finally:
        rows = list(rec.rows)
        rec.destroy_node()
        rclpy.shutdown()
        stop(launch)
    for r in rows:
        r["truth"] = {w.name: [float(v) for v in w.position(r["t"])] for w in walkers}
    json.dump({"scenario": args.scenario, "walk_start": walkers[0].start, "rows": rows, "frames": rec.frames},
              open(out / "log.json", "w"))
    print(f"recorded {len(rows)} rows, {len(rec.frames)} frames in {time.time() - t_wall:.0f} s -> {out}")


if __name__ == "__main__":
    main()
