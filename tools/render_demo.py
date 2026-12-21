#!/usr/bin/env python3
"""Turn a recorded run into the demo video: camera view (left) + top-down map (right).

    python3 tools/render_demo.py media/run_demo --mp4 media/demo.mp4 --gif media/demo.gif

Runs anywhere (no ROS needed). Needs: numpy, matplotlib, Pillow, PyYAML, imageio-ffmpeg (for the MP4).
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Polygon
from PIL import Image

STATE_COLORS = {"WAIT": "#9e9e9e", "FOLLOW": "#2e7d32", "LOST": "#ef6c00", "SEARCH": "#6a1b9a", "STOP": "#c62828"}
TITLE = "ros2-person-following-robot  ·  YOLO26-pose · BoT-SORT · RGB-D depth · Nav2"


def load_map(run_dir):
    """The map the robot used (record_demo.py copies Nav2's depot map into the run folder)."""
    meta = yaml.safe_load((run_dir / "map.yaml").read_text())
    img = np.array(Image.open(run_dir / meta["image"]))
    h, w = img.shape
    ox, oy, res = meta["origin"][0], meta["origin"][1], meta["resolution"]
    return img, (ox, ox + w * res, oy, oy + h * res)


def robot_shape(x, y, yaw, size=0.45):
    pts = np.array([[size, 0], [-0.6 * size, 0.5 * size], [-0.6 * size, -0.5 * size]])
    c, s = math.cos(yaw), math.sin(yaw)
    return pts @ np.array([[c, s], [-s, c]]) + [x, y]


def render(run_dir: Path, start_margin=3.0, end_margin=4.0, speedup=2.0):
    log = json.load(open(run_dir / "log.json"))
    rows, frames = log["rows"], log["frames"]
    t_rows = np.array([r["t"] for r in rows])
    t0 = log["walk_start"] - start_margin
    t1 = t_rows[-1] - end_margin
    frames = [(t, name) for t, name in frames if t0 <= t <= t1]
    capture_fps = len(frames) / max(1e-6, frames[-1][0] - frames[0][0])
    fps = capture_fps * speedup

    map_img, extent = load_map(run_dir)
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    fig.text(0.5, 0.965, TITLE, ha="center", va="center", fontsize=15, weight="bold", color="#263238")
    ax_cam = fig.add_axes([0.01, 0.06, 0.56, 0.84])
    ax_map = fig.add_axes([0.585, 0.08, 0.405, 0.82])
    ax_cam.axis("off")
    cam = ax_cam.imshow(np.zeros((480, 640, 3), np.uint8))
    ax_cam.set_title("robot camera: detection, tracking, target", fontsize=11, color="#455a64")

    ax_map.imshow(map_img, cmap="gray", extent=extent, alpha=0.9)
    truth = np.array([r["truth"]["target"] for r in rows])
    ax_map.plot(truth[:, 0], truth[:, 1], "--", color="#ff9800", lw=1.2, alpha=0.6, label="target's walk (ground truth)")
    xs = np.r_[[r["x"] for r in rows], truth[:, 0]]
    ys = np.r_[[r["y"] for r in rows], truth[:, 1]]
    ax_map.set(xlim=(xs.min() - 1.5, xs.max() + 1.5), ylim=(ys.min() - 1.5, ys.max() + 1.5), aspect="equal")
    ax_map.set_xticks([]); ax_map.set_yticks([])
    ax_map.set_title("map (Nav2 + AMCL)", fontsize=11, color="#455a64")
    trail, = ax_map.plot([], [], color="#1565c0", lw=2, label="robot path")
    body = Polygon(np.zeros((3, 2)), closed=True, color="#1565c0", zorder=5); ax_map.add_patch(body)
    others = ax_map.scatter([], [], s=90, c="#2e7d32", edgecolors="white", zorder=6, label="detected people")
    target = ax_map.scatter([], [], s=150, c="#d32f2f", edgecolors="white", zorder=7, label="target")
    ax_map.legend(loc="lower left", fontsize=8, framealpha=0.85)
    state_box = fig.text(0.79, 0.035, "", ha="center", va="center", fontsize=13, weight="bold", color="white",
                         bbox=dict(boxstyle="round,pad=0.4", fc="#9e9e9e", ec="none"))

    out = []
    for t, name in frames:
        k = int(np.clip(np.searchsorted(t_rows, t), 0, len(rows) - 1))
        r = rows[k]
        cam.set_data(np.array(Image.open(run_dir / "frames" / name).convert("RGB")))
        path = np.array([(q["x"], q["y"]) for q in rows[:k + 1]])
        trail.set_data(path[:, 0], path[:, 1])
        body.set_xy(robot_shape(r["x"], r["y"], r["yaw"]))
        tid = None if r["target_id"] is None else str(r["target_id"])
        pts_o = [(x, y) for pid, x, y in r["people"] if pid != tid or not r["target_seen"]]
        pts_t = [(x, y) for pid, x, y in r["people"] if pid == tid and r["target_seen"]]
        others.set_offsets(np.array(pts_o) if pts_o else np.empty((0, 2)))
        target.set_offsets(np.array(pts_t) if pts_t else np.empty((0, 2)))
        state_box.set_text(f"  {r['state']}  ")
        state_box.get_bbox_patch().set_facecolor(STATE_COLORS.get(r["state"], "#9e9e9e"))
        fig.canvas.draw()
        out.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return out, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--mp4", type=Path)
    ap.add_argument("--gif", type=Path)
    ap.add_argument("--speedup", type=float, default=2.0)
    ap.add_argument("--gif-width", type=int, default=800)
    args = ap.parse_args()
    frames, fps = render(args.run_dir, speedup=args.speedup)
    print(f"{len(frames)} frames at {fps:.1f} fps ({len(frames) / fps:.0f} s)")
    if args.mp4:
        import imageio_ffmpeg
        h, w = frames[0].shape[:2]
        writer = imageio_ffmpeg.write_frames(str(args.mp4), (w, h), fps=fps, codec="libx264", quality=8,
                                             pix_fmt_out="yuv420p", macro_block_size=8)
        writer.send(None)
        for f in frames:
            writer.send(np.ascontiguousarray(f))
        writer.close()
        print("wrote", args.mp4)
    if args.gif:
        h, w = frames[0].shape[:2]
        size = (args.gif_width, int(h * args.gif_width / w))
        pil = [Image.fromarray(f).resize(size, Image.LANCZOS) for f in frames[::2]]
        pil[0].save(args.gif, save_all=True, append_images=pil[1:], duration=int(2000 / fps), loop=0, optimize=True)
        print("wrote", args.gif)


if __name__ == "__main__":
    main()
