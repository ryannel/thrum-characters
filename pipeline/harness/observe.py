"""Observations of an upright clothed adult. Offline, at the original pixel scale."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from base import ROOT

POSE = ROOT / ".cache/body83/pose_landmarker_full.task"
FACE = ROOT / ".cache/face_landmarker.task"
WEIGHTS = {
    POSE: "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
    FACE: "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
}


@lru_cache(maxsize=2)
def detector(model):
    import mediapipe as mp

    if sha256(model.read_bytes()).hexdigest() != WEIGHTS[model]:
        raise ValueError(f"Check the offline copy of {model.name}")
    vision = mp.tasks.vision
    base = mp.tasks.BaseOptions(model_asset_path=str(model))
    if model == POSE:
        opts = vision.PoseLandmarkerOptions(
            base_options=base, output_segmentation_masks=True
        )
        return vision.PoseLandmarker.create_from_options(opts)
    opts = vision.FaceLandmarkerOptions(base_options=base)
    return vision.FaceLandmarker.create_from_options(opts)


def detect(model, rgb):
    import mediapipe as mp

    picture = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    return detector(model).detect(picture)


def silhouette(rgb, matte):
    """Use pose confidence for seeds and colour boundaries for the final contour."""
    cv2.setRNGSeed(123)
    h, w = rgb.shape[:2]
    sz = round(w * 1080 / h), 1080
    im = cv2.resize(rgb, sz, interpolation=cv2.INTER_AREA)
    p = cv2.resize(matte, sz, interpolation=cv2.INTER_LINEAR)
    coarse = (p > 0.46).astype(np.uint8)
    d = cv2.distanceTransform(coarse, cv2.DIST_L2, 5) - cv2.distanceTransform(
        1 - coarse, cv2.DIST_L2, 5
    )
    labels = np.where(d > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    labels[d < -28] = cv2.GC_BGD
    labels[(d > 14) & (p > 0.96)] = cv2.GC_FGD
    cv2.grabCut(im, labels, None, None, None, 4, cv2.GC_INIT_WITH_MASK)
    _, parts, stats, _ = cv2.connectedComponentsWithStats(labels % 2)
    mask = (parts == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype("u1")
    return cv2.resize(mask * 255, (w, h), interpolation=cv2.INTER_LINEAR) > 127


def measurements(rgb, front):
    h, w = rgb.shape[:2]
    result = detect(POSE, rgb)
    if not result.pose_landmarks:
        raise ValueError("No complete figure detected")
    pose = np.array(
        [[p.x * w, p.y * h, p.visibility] for p in result.pose_landmarks[0]]
    )
    mask = silhouette(rgb, result.segmentation_masks[0].numpy_view())
    face = np.zeros((0, 2))
    if front:
        r = int(0.103 * h)
        x, y = np.rint(pose[0, :2]).astype(int)
        x, y = max(0, x - r), max(0, y - r)
        tile = rgb[y : y + 2 * r, x : x + 2 * r]
        pts = detect(FACE, tile).face_landmarks
        if not pts:
            raise ValueError("Missing face landmarks on the front")
        face = np.array(
            [[x + p.x * tile.shape[1], y + p.y * tile.shape[0]] for p in pts[0]]
        )
    return mask, pose, face


def capture(image, path, source_sha, front=False):
    """Keep the original design private and cache even the detector results."""
    path = Path(path)
    rgb = np.asarray(image.convert("RGB"))
    digest = sha256(rgb.tobytes()).hexdigest()
    version = sha256(Path(__file__).read_bytes()).hexdigest()
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if str(data["digest"]) != digest or str(data["source"]) != source_sha:
                raise ValueError("Design changed. Start a fresh output folder.")
            if str(data["version"]) == version:
                return
    mask, pose, face = measurements(rgb, front)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        mask=mask,
        pose=pose,
        face=face,
        source=source_sha,
        digest=digest,
        version=version,
    )
    image = image.convert("RGB")
    image.thumbnail((1280, 1800))
    image.save(path.with_suffix(".jpg"), quality=96, subsampling=0)
    h, w = mask.shape
    scale = 735 / h
    sz = round(w * scale), 735
    proof = image.resize(sz, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(proof)
    for c in cv2.findContours(mask.astype("u1"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[
        0
    ]:
        points = [tuple(p) for p in (c[:, 0] * scale).round().astype(int).tolist()]
        draw.line(points + [points[0]], width=1, fill="#10d3bf")
    for x, y, _ in pose[[11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]]:
        x *= scale
        y *= scale
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#f7cf4d", outline="#322b26")
    proof.save(path.with_name(path.stem + "-check.jpg"), quality=94, subsampling=0)
