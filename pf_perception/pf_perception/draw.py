"""Annotated camera image: person boxes, the TARGET label, the target's skeleton and a status banner. No ROS needed.

Tracker IDs are internal (a person who is hidden for a moment comes back with a new ID), so they are not shown."""
from __future__ import annotations

import cv2
import numpy as np

SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
TARGET, OTHER, BONES = (230, 40, 40), (40, 200, 60), (255, 210, 0)      # RGB


LOCKED_BANNER_S = 6.0                 # how long "Target locked: ..." stays up after registration
HOW = {"gesture": "raised hand", "closest person in front": "nearest person at start"}


def banner_text(selector, t, target_visible):
    if not selector.registered:
        return "Raise a hand to be followed"
    if not target_visible:
        return "Target lost: searching"
    if t - selector.registered_t < LOCKED_BANNER_S:
        return f"Target locked: {HOW.get(selector.registered_by, selector.registered_by)}"
    return "Following target"


def annotate(rgb, people, keypoints, target_id, banner):
    """people: {id: Person}; keypoints: {id: (17x2 xy, 17 confidences)}. Returns a new RGB image."""
    img = np.ascontiguousarray(rgb.copy())
    scale = max(1.0, img.shape[1] / 640)
    font, th = cv2.FONT_HERSHEY_SIMPLEX, max(1, int(2 * scale))
    banner_h = int(26 * scale)
    for tid, p in people.items():
        is_target = tid == target_id
        color = TARGET if is_target else OTHER
        x1, y1, x2, y2 = p.box.astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, th + (1 if is_target else 0))
        label = " ".join(w for w, on in (("TARGET", is_target), ("hand up", p.raised_hand)) if on)
        if not label:
            continue
        (tw, tht), _ = cv2.getTextSize(label, font, 0.5 * scale, th)
        ty = y1 if y1 - tht - 4 > banner_h else max(y1, banner_h) + tht + 6     # inside the box if no room above
        cv2.rectangle(img, (x1, ty - tht - 4), (x1 + tw + 4, ty), color, -1)
        cv2.putText(img, label, (x1 + 2, ty - 3), font, 0.5 * scale, (255, 255, 255), th)
        if (is_target or p.raised_hand) and tid in keypoints:
            kp, kc = keypoints[tid]
            for a, b in SKELETON:
                if kc[a] > 0.5 and kc[b] > 0.5:
                    cv2.line(img, tuple(kp[a].astype(int)), tuple(kp[b].astype(int)), BONES, th)
    cv2.rectangle(img, (0, 0), (img.shape[1], banner_h), (0, 0, 0), -1)
    cv2.putText(img, banner, (8, int(18 * scale)), font, 0.55 * scale, (255, 255, 255), th)
    return img
