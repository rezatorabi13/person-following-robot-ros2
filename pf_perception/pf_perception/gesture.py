"""Raised-hand detection from COCO body keypoints (as returned by YOLO pose models)."""
from __future__ import annotations

import numpy as np

# COCO keypoint indices
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 5, 6, 7, 8, 9, 10


def raised_hand(keypoints, confidences, min_conf=0.5):
    """True if either wrist is clearly above its shoulder (image y grows downwards).

    keypoints: (17, 2) pixel coordinates; confidences: (17,) keypoint confidences."""
    kp, kc = np.asarray(keypoints, float), np.asarray(confidences, float)
    for wrist, elbow, shoulder in [(L_WRIST, L_ELBOW, L_SHOULDER), (R_WRIST, R_ELBOW, R_SHOULDER)]:
        if kc[wrist] < min_conf or kc[shoulder] < min_conf:
            continue
        torso = abs(kp[shoulder, 1] - kp[elbow, 1]) if kc[elbow] >= min_conf else 0.0
        margin = max(5.0, 0.3 * torso)                       # wrist must be well above the shoulder
        if kp[wrist, 1] < kp[shoulder, 1] - margin:
            return True
    return False
