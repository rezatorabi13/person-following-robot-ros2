"""From a person's bounding box and the depth image to a 3D point in the camera frame."""
from __future__ import annotations

import numpy as np


def person_depth(box, depth, percentile=25.0, min_pixels=5):
    """Distance to a person [m] from an aligned depth image, or None.

    The box also contains background (between the legs, beside the arms). The person is the nearest thing
    inside their own box, so we take a low percentile of the depths over the upper body, not the median of
    the box centre, which often lands between the legs and measures the wall behind."""
    x1, y1, x2, y2 = box
    h, w = depth.shape
    r0, r1 = int(max(0, y1 + 0.1 * (y2 - y1))), int(min(h, y1 + 0.6 * (y2 - y1)) + 1)
    c0, c1 = int(max(0, x1 + 0.2 * (x2 - x1))), int(min(w, x2 - 0.2 * (x2 - x1)) + 1)
    patch = depth[r0:r1, c0:c1]
    patch = patch[np.isfinite(patch) & (patch > 0.1)]
    if patch.size < min_pixels:
        return None
    return float(np.percentile(patch, percentile))


def backproject(u, v, z, K):
    """Pixel (u, v) at depth z -> 3D point (x right, y down, z forward) in the camera's optical frame."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])
