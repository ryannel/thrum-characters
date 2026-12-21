"""Image-space diagnostics on untouched pixels. No remote model or portrait synthesis."""

import os
from pathlib import Path
import sys
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANK = ROOT / ".cache/references82"
sys.path.insert(0, str(ROOT / "pipeline"))
from sculpt.evidence import iou  # noqa: E402

CARDINAL = ["Front", "Left", "Rear", "Right"]
ORBIT = [
    "Front",
    "L 45",
    "Left",
    "L 135",
    "Rear",
    "R 135",
    "Right",
    "R 45",
    "High",
    "Low",
]
YAW = dict(zip(ORBIT, [0, 45, 90, 135, 180, 225, 270, 315, 0, 0]))
# Stable contour, eye, nose and lip landmarks. Exclude brow hair and iris from the error.
POINTS = [
    10,
    127,
    356,
    234,
    454,
    172,
    397,
    152,
    33,
    133,
    362,
    263,
    159,
    386,
    145,
    374,
    6,
    1,
    98,
    327,
    2,
    61,
    291,
    0,
    17,
]


def component(rgb, threshold=225):
    mask = (rgb.min(2) < threshold).astype("uint8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        raise ValueError("Empty frame")
    ix = 1 + int(stats[1:, 4].argmax())
    x, y, w, h, area = map(int, stats[ix])
    return labels == ix, [x, y, w, h], int(mask.sum() - area)


def detect(rgb, box=None):
    from capture_light import landmarks

    os.environ["THRUM_OFFLINE"] = "1"
    x, y, w, h = box or [0, 0, *rgb.shape[:2][::-1]]
    points = landmarks(rgb[y : y + h, x : x + w])
    if not points:
        return None
    p = np.asarray(points) + [x, y]
    a, b = p[[468, 473]]
    center = (a + b) * 0.5
    scale = float(np.linalg.norm(b - a))
    right = (b - a) / scale
    matrix = np.array([right, [-right[1], right[0]]])
    unit = (p[POINTS] - center) @ matrix.T / scale
    return dict(
        pupil=round(scale, 2),
        mouth=round(float(np.linalg.norm(p[61] - p[291])), 2),
        eyes=center.round(2).tolist(),
        axis=right.round(6).tolist(),
        points=unit.round(5).tolist(),
    )


def distance(ref, other):
    if ref is None or other is None:
        return None
    a, b = (np.array(r["points"]) for r in [ref, other])
    return round(float(np.linalg.norm(a - b, axis=1).mean()), 4)


def normalise(mask, box):
    x, y, w, h = box
    scale = 900 / h
    M = np.array(
        [[scale, 0, 450 - scale * (x + (w - 1) / 2)], [0, scale, 1 - scale * y]]
    )
    return cv2.warpAffine(
        mask.astype("uint8"), M, (900, 902), flags=cv2.INTER_NEAREST
    ).astype(bool)


def skin(rgb, mask):
    # Warm chroma against the deliberately blue kit. Check against the original.
    red, green, blue = cv2.split(rgb.astype("int16"))
    return mask & (red > blue + 5) & (red >= green - 6)


def contour(mask, box, right=False):
    """External envelope only, at equivalent stature. Compare to the abdomen at 38%."""
    _, y, _, h = box
    if right:
        mask = mask[:, ::-1]
    front = mask.argmax(1)
    # Median over 0.4% of stature, 0.1% sampling.
    grid = np.arange(180, 461)
    rows = y + np.rint(h * (grid[:, None] + np.arange(-2, 3)) * 0.001).astype(int)
    edge = np.median(front[rows], axis=1)
    z = (edge[200] - edge) / h * 1000
    peak = 60 + np.argmax(z[60:156])
    return dict(
        prominence=round(float(z[peak]), 2),
        peak=round(float(grid[peak] / 10), 1),
        drop=round(float(z[peak] - z[180]), 2),
        curve=z[::5].round(2).tolist(),
    )


def cell(im, i, grid):
    cols, rows = grid
    w, h = im.width / cols, im.height / rows
    x, y = i % cols, i // cols
    return [round(x * w), round(y * h), round((x + 1) * w), round((y + 1) * h)]


def analyse(rgb, name):
    mask, box, extra = component(rgb)
    x, y, w, h = box
    margin = min(x, y, rgb.shape[0] - y - h, rgb.shape[1] - x - w)
    exposed = skin(rgb, mask)
    result = dict(
        box=box,
        other=extra,
        margin=margin,
        skin=round(float(exposed.sum() / mask.sum()), 4),
    )
    if name == "Front":
        pad = int(h * 0.107)
        mid = x + w // 2
        result["face"] = detect(
            rgb, [max(0, mid - pad), max(0, y - h // 50), 2 * pad, int(0.22 * h)]
        )
        # Count separated finger runs on either side outside the trunk.
        result["digits"] = []
        for side in [mask, mask[:, ::-1]]:
            a = side[
                int(y + h * 0.45) : int(y + h * 0.625),
                : int((side.shape[1] - h * 0.33) / 2),
            ]
            result["digits"].append(
                int((np.diff(a.astype("int8"), axis=1) == 1).sum(1).max(initial=0))
            )
    if name in ("Left", "Right"):
        result["profile"] = contour(mask, box, name == "Right")
    return result, mask, exposed


def agreement(masks, stats):
    def canonical(view):
        return normalise(masks[view], stats[view]["box"])

    heights = [s["box"][3] for s in stats.values()]
    return dict(
        spread=round(float(np.ptp(heights) / np.mean(heights)), 4),
        facing=round(iou(canonical("Front"), canonical("Rear")[:, ::-1]), 4),
        sides=round(iou(canonical("Left"), canonical("Right")[:, ::-1]), 4),
    )
