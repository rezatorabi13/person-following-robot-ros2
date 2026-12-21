#!/usr/bin/env python3
"""Gesture registration on a real video: the robot's perception code (YOLO26-pose + BoT-SORT + raised-hand rule
+ target selection + drawing), run offline on a stock clip. No ROS needed.

    python tools/gesture_demo.py --mp4 media/gesture.mp4 --gif media/gesture.gif

Default clip: "Man Waving His Hand While Looking at the Camera" from Pexels (Pexels License: free to use and modify;
the original clip is not redistributed in this repository, it is downloaded to a cache folder):
https://www.pexels.com/video/man-waving-his-hand-while-looking-at-the-camera-10374292/
"""
import argparse
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pf_perception"))          # use the robot's own perception modules
from pf_perception.draw import annotate, banner_text     # noqa: E402
from pf_perception.gesture import raised_hand            # noqa: E402
from pf_perception.target import Person, TargetSelector  # noqa: E402

CLIP_URL = "https://www.pexels.com/download/video/10374292/"
CLIP_PAGE = "pexels.com/video/10374292"


def download(url, cache):
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", url)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            cache.write_bytes(r.read())
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, help="input video (default: download the Pexels clip)")
    ap.add_argument("--model", default=str(Path.home() / "pf_models" / "yolo26s-pose.pt"))
    ap.add_argument("--mp4", type=Path)
    ap.add_argument("--gif", type=Path)
    ap.add_argument("--width", type=int, default=960, help="output width")
    args = ap.parse_args()

    from ultralytics import YOLO
    video = args.video or download(CLIP_URL, Path.home() / ".cache" / "pf_demo" / "pexels_10374292.mp4")
    model_path = args.model if Path(args.model).exists() else "yolo26s-pose.pt"   # downloads if missing
    model = YOLO(model_path)
    tracker = str(REPO / "pf_perception" / "config" / "botsort.yaml")
    selector = TargetSelector(mode="gesture", gesture_hold_s=1.0)

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames, k = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(bgr, (args.width, int(h * args.width / w))), cv2.COLOR_BGR2RGB)
        res = model.track(rgb, persist=True, tracker=tracker, classes=[0], conf=0.1, imgsz=640, verbose=False)[0]
        people, keypoints = {}, {}
        if res.boxes.id is not None and res.keypoints is not None:
            kps, kcs = res.keypoints.xy.cpu().numpy(), res.keypoints.conf.cpu().numpy()
            for i, (box, tid) in enumerate(zip(res.boxes.xyxy.cpu().numpy(), res.boxes.id.cpu().numpy().astype(int))):
                # no depth camera here: a rough position from the box size, used only to keep the identity
                z = 1000.0 * 1.0 / max(box[3] - box[1], 1.0)
                xy = np.array([((box[0] + box[2]) / 2 - rgb.shape[1] / 2) / 1000.0 * z, z])
                people[tid] = Person(box=box, xy=xy, distance=None, raised_hand=raised_hand(kps[i], kcs[i]))
                keypoints[tid] = (kps[i], kcs[i])
        target_id, target_xy, events = selector.update(k / fps, people, rgb.shape[1])
        for e in events:
            print(f"{k / fps:5.2f} s: {e}")
        img = annotate(rgb, people, keypoints, target_id, banner_text(selector, k / fps, target_xy is not None))
        cv2.putText(img, f"video: {CLIP_PAGE}", (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        frames.append(img)
        k += 1
    print(f"{len(frames)} frames at {fps:.0f} fps")

    if args.mp4:
        import imageio_ffmpeg
        hh, ww = frames[0].shape[:2]
        writer = imageio_ffmpeg.write_frames(str(args.mp4), (ww, hh), fps=fps, codec="libx264", quality=8,
                                             pix_fmt_out="yuv420p", macro_block_size=8)
        writer.send(None)
        for f in frames:
            writer.send(np.ascontiguousarray(f))
        writer.close()
        print("wrote", args.mp4)
    if args.gif:
        from PIL import Image
        step = max(1, round(fps / 8))                      # about 8 frames per second, 480 px wide: a light GIF
        gw = 480
        pil = [Image.fromarray(f).resize((gw, int(f.shape[0] * gw / f.shape[1])), Image.LANCZOS) for f in frames[::step]]
        pil[0].save(args.gif, save_all=True, append_images=pil[1:], duration=int(1000 * step / fps), loop=0, optimize=True)
        print("wrote", args.gif)


if __name__ == "__main__":
    main()
