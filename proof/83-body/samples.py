"""Measure landmarks in each native photo. No model downloads or credentials."""

from pathlib import Path
import cv2
import numpy as np

import photos
from photos import bank, orbit, WORK
from capture_light import landmarks

MODELS = {
    "hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    "pose_landmarker_full.task": "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
}
ANGLE = dict(front=(0, 0), left45=(45, 0), left=(90, 0), left135=(135, 0), rear=(180, 0),
             right135=(-135, 0), right=(-90, 0), right45=(-45, 0), high=(45, 35), low=(-135, -35))


def model(name):
    path = WORK / name
    if not path.is_file() or bank.filehash(path) != MODELS[name]:
        raise FileNotFoundError(f"Restore {path} (SHA-256 {MODELS[name]})")
    return str(path)


def points(landmarks, shape, dim=2):
    return np.array([[p.x * shape[1], p.y * shape[0], p.visibility][:dim] for p in landmarks])


def detect(rgb, task):
    import mediapipe as mp
    vision = mp.tasks.vision
    if task == "pose":
        base = mp.tasks.BaseOptions(model_asset_path=model("pose_landmarker_full.task"))
        opts = vision.PoseLandmarkerOptions(base_options=base)
        factory = vision.PoseLandmarker
    else:
        base = mp.tasks.BaseOptions(model_asset_path=model("hand_landmarker.task"))
        opts = vision.HandLandmarkerOptions(base_options=base, min_hand_detection_confidence=.35)
        factory = vision.HandLandmarker
    with factory.create_from_options(opts) as detector:
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = detector.detect(img)
        candidates = result.pose_landmarks if task == "pose" else result.hand_landmarks
        return points(candidates[0], rgb.shape, 3 if task == "pose" else 2) if candidates else None


def crop(rgb, center, half):
    x, y = np.maximum(0, np.rint(center - half).astype(int))
    u, v = np.rint(center + half).astype(int)
    return rgb[y:v, x:u], np.array([x, y])


def measure(rgb, name):
    h, w = rgb.shape[:2]
    scale = h / 1536
    small = cv2.resize(rgb, (round(w / scale), 1536), interpolation=cv2.INTER_AREA)
    mask, rect = photos.silhouette(small)
    x, y, width, height = rect
    pose = detect(small, "pose")
    obs = dict(size=[w, h], box=(np.array(rect) * scale).round(2).tolist())
    if pose is None:
        return obs
    pose[:, :2] *= scale
    obs["pose"] = pose.round(4).tolist()
    if name in ("front", "left45", "right45", "high"):
        pad = .107 * height * scale
        center = pose[0, :2] if name != "front" else scale * np.array([x + width / 2, y + .09 * height])
        patch, origin = crop(rgb, center, pad)
        face = landmarks(patch)
        if face:
            obs["face"] = (np.array(face) + origin).round(3).tolist()
    if name in ("front", "rear", "left45", "right45", "left135", "right135"):
        for side, index in (("left", 15), ("right", 16)):
            center = pose[[index, index + 2, index + 4, index + 6], :2].mean(0)
            patch, origin = crop(rgb, center, .097 * height * scale)
            hand = detect(patch, "hand")
            if hand is not None:
                obs[side] = (hand + origin).round(2).tolist()
    return obs


def read(name, spec, raw=None):
    if raw is None:
        raw = photos.check(spec["attempt"], spec["sha256"])[0]
    key = bank.digest(bank.encode([bank.digest(Path(__file__).read_bytes()), name, spec]))
    path = WORK / "sample" / (key + ".json")
    if not path.exists():
        rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR_RGB)
        bank.atomic(path, bank.encode(measure(rgb, name)))
    return bank.read(path)


if __name__ == "__main__":
    for name, spec in bank.read(photos.PINNED).items():
        result = read(name, spec)
        print(name, list(result))
        if "pose" in result:
            print(np.rint(result["pose"])[[0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28], :2].astype(int).tolist())
        if "left" in result:
            print("Fingers", np.rint(result["left"])[[0,4,8,12,16,20]].astype(int).tolist())
