"""Decode one registered view from a verified set. Preserve uncertainty and native colour."""

import numpy as np
import cv2
from bank import REVIEW, read, filehash
from texture import rgb
from measure import iou
from depth.palette import decode as rainbow, reliable
from fields import metrics, orientation

HEAD_NAMES = (
    "front",
    "left45",
    "left",
    "left135",
    "rear",
    "right135",
    "right",
    "right45",
    "above",
    "below",
)


def load(code):
    if len(code) != 64 or any(c not in "0123456789abcdef" for c in code):
        raise ValueError("Invalid review digest")
    path = REVIEW / (code + ".json")
    if filehash(path) != code:
        raise ValueError("Changed " + str(path))
    return read(path)


def mask(frame):
    return rgb(frame, "mask")[:, :, 0] > 128


def garment(colour, foreground):
    """Only detect saturated blue material. Other materials can still be present."""
    r, g, b = cv2.split(colour.astype("i2"))
    known = (b > r + 12) & (b > g + 6) & foreground
    n, labels, stats, _ = cv2.connectedComponentsWithStats(known.astype("uint8"))
    bottom = max(24, int(foreground.sum() * 0.00006))
    return (labels > 0) & (stats[labels, -1] >= bottom)


def material_masks(colour, foreground, box, body=True):
    """Projectable colours only. The dedicated head sheet owns facial features."""
    f = {"box": box}
    coverage = garment(colour, foreground) if body else np.zeros_like(foreground)
    # The conservative band also covers the colour-to-map edge registration error.
    margin = max(2, round(f["box"][3] * 0.005))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1)
    )
    covered_near = cv2.dilate(coverage.astype("uint8"), kernel) > 0
    inside = cv2.erode(foreground.astype("uint8"), kernel) > 0
    eligible = inside & ~covered_near
    if body:
        eligible[: round(box[1] + box[3] * 0.14)] = False
    return coverage, covered_near, eligible


def decode(row, angle, signs=None):
    f = row["frames"][angle]
    colour = rgb(f)
    foreground = mask(f)
    raw = rgb(f, "depth")
    if row["kind"] == "face":
        z = rainbow(raw)
        depth_ok = reliable(z, (raw.min(2) < 235) & foreground)
    else:
        gray = raw.astype("f").mean(2)
        depth_ok = gray > 8
        z = (gray - 128) / (900 if row["kind"] == "detail" else 224)
    if signs is None:
        signs = row["inputs"]["axes"]
    if set(signs) != {"x", "y"} or set(signs.values()) - {"keep", "invert"}:
        raise ValueError("Unknown normal axes")
    normals = rgb(f, "normal")
    # The loose >96 support threshold includes antialiased boundary pixels.
    # A first hit on an opaque surface still needs to face the camera.
    registered = foreground & depth_ok & (normals[:, :, 2] > 96)
    back_facing = registered & (normals[:, :, 2] <= 127)
    valid = registered & ~back_facing
    if not valid.any():
        raise ValueError(f"No forward-facing samples for {angle}")
    basis = np.array(
        [1 if signs["x"] == "invert" else -1, -1 if signs["y"] == "invert" else 1, 1],
        "f",
    )
    directions = (normals.astype("f") - 127.5) * basis
    directions /= np.linalg.norm(directions, axis=2, keepdims=True)
    directions[~valid] = 0
    z[~valid] = np.nan
    coverage, covered_near, candidates = material_masks(
        colour, foreground, f["box"], row["kind"] == "body"
    )
    # Abrupt occlusion steps and background transitions are unreliable for slopes.
    near = cv2.erode(valid.astype("uint8"), np.ones((5, 5), "uint8")) > 0
    z0 = np.nan_to_num(z)
    delta = cv2.dilate(z0, np.ones((3, 3), "uint8")) - cv2.erode(
        z0, np.ones((3, 3), "uint8")
    )
    jump = max(0.005, float(np.ptp(np.percentile(z[valid], [5, 95]))) * 0.15)
    reduced = valid & (~near | covered_near | (delta > jump))
    return dict(
        colour=colour,
        foreground=foreground,
        blueCoverage=coverage,
        colourCandidate=candidates,
        depth=z,
        normal=directions,
        valid=valid,
        backFacing=back_facing,
        lowConfidence=reduced,
        derivedNormals=np.array("normalSource" in row["inputs"]),
    )


def check_heads(row, neck=True):
    """Inspect palette and directions on a reduced grid, preserving the original pixels."""
    results = {}
    for angle in row["views"]:
        f = row["frames"][angle]

        def resize(k):
            im = rgb(f, k)
            h, w = im.shape[:2]
            return cv2.resize(
                im, (round(512 * w / h), 512), interpolation=cv2.INTER_AREA
            )

        col, depth, normal = map(resize, ("colour", "depth", "normal"))
        m = resize("mask")[:, :, 0] > 128
        fg = depth.min(2) < 235
        z = rainbow(depth)
        lo, hi = np.percentile(z[m & fg], [1, 99])
        gray = np.where(fg, 16 + np.clip((z - lo) / max(1e-6, hi - lo), 0, 1) * 224, 0)
        data = metrics(
            col,
            np.repeat(gray[:, :, None], 3, axis=2).astype("uint8"),
            normal,
            neck=neck and angle != "High",
        )
        data["depthIoU"] = round(iou(m, fg), 4)
        data["normalIoU"] = round(iou(m, normal[:, :, 2] > 96), 4)
        results[angle] = data
    return dict(axes=orientation(results), metrics=results)


def meta(row, angle, kind, capture, cameras, axes):
    frame = row["frames"][angle]
    source = "predicted"
    if kind == "body":
        camera = cameras[angle]
        data = dict(
            requested=camera["angle"],
            estimated=camera.get("search", {}).get("angle"),
            fitGrid=camera["shape"][::-1],
            projection=camera["camera"],
            basis="Mask fit to four cardinal views"
            if "search" in camera
            else "Nominal cardinal, centred and scaled on mask",
            depthOffsetInFit=camera["bias"],
        )
        if row["inputs"].get("normalSource"):
            source = "derived from depth"
    elif kind == "head":
        label = HEAD_NAMES[row["views"].index(angle)]
        data = dict(
            requested=label,
            rotation=capture["rotations"].get(label),
            basis="Earlier head fit, orientation only. Distinct crop and local frame.",
        )
    else:
        data = dict(
            requested=angle,
            estimated=None,
            basis="Local part view. Scale and wrist or ankle rotation uncalibrated.",
        )
    return dict(
        name=angle,
        side="anatomical right requested" if kind == "detail" else "full turn",
        crop=frame["crop"],
        images=frame["images"],
        camera=data,
        normals=source,
        axes=axes,
        depth="predicted relative",
        pose=(
            "low A"
            if kind == "body"
            else "neutral"
            if kind == "head"
            else "isolated part"
        ),
        interpretation="Range and slope only. No unseen colour. No metric depth guarantee.",
    )
