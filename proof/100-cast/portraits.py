"""Neutral geometry checks on synthetic faces. No identity embeddings."""

from cache100 import folder, proof, digest, photo, read, write, ROOT
from sheet import board, save
from PIL import Image
import sys
import argparse
import cv2
import numpy as np
from functools import lru_cache
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(ROOT / "pipeline"))
from harness.observe import FACE, WEIGHTS


@lru_cache(maxsize=1)
def model():
    import mediapipe as mp

    face = mp.tasks.vision.FaceLandmarker
    if digest(FACE) != WEIGHTS[FACE]:
        raise ValueError("Check landmark model")
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE)),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )
    return face.create_from_options(opts)


def capture(k, whole=False):
    base = folder(k)
    path = base / ("plate_face.npz" if whole else "features.npz")
    if not path.exists():
        import mediapipe as mp

        im = proof(k)
        if whole:
            from calipers import measure

            rgb, mask, p = measure(k)
            x, y = p[0, :2] / rgb.shape[1::-1] * im.size
            w = im.height * 0.12
            crop = (int(x - w), int(y - w), int(x + w), int(y + w))
        else:
            crop = (0, 0, *im.size)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(im.crop(crop)))
        res = model().detect(image)
        if not res.face_landmarks:
            raise ValueError("Missing landmarks " + k)
        m = np.array([(p.x, p.y, p.z) for p in res.face_landmarks[0]])
        m[:, :2] = (
            m[:, :2] * [crop[2] - crop[0], crop[3] - crop[1]] + crop[:2]
        ) / im.size
        b = {v.category_name: v.score for v in res.face_blendshapes[0]}
        with path.with_suffix(".part").open("xb") as file:
            np.savez(
                file,
                marks=m,
                names=list(b),
                scores=list(b.values()),
                matrix=res.facial_transformation_matrixes[0],
            )
        path.with_suffix(".part").rename(path)
        write(
            path.with_suffix(".json"),
            dict(
                source=digest(photo(k)),
                sha256=digest(path),
                model=WEIGHTS[FACE],
                version=mp.__version__,
                box=crop,
            ),
        )
    meta = read(path.with_suffix(".json"))
    if meta["source"] != digest(photo(k)) or meta["sha256"] != digest(path):
        raise ValueError("Stale tracking")
    return dict(np.load(path, allow_pickle=False))


def aligned(key, whole=False, size=(550, 682), ipd=182):
    obs = capture(key, whole)
    src = proof(key)
    pts = obs["marks"][:, :2] * src.size - 0.5
    R = obs["matrix"][:3, :3]
    R = Rotation.from_matrix(R / np.linalg.norm(R, axis=0)).as_euler(
        "yxz", degrees=True
    )
    mid = (pts[468] + pts[473]) * 0.5
    v = pts[473] - pts[468]
    M = np.array([[v[0], v[1]], [-v[1], v[0]]]) * ipd / (v @ v)
    H = np.column_stack([M, np.array([size[0] * 0.5, size[1] * 0.408]) - M @ mid])
    dst = cv2.warpAffine(
        np.array(src),
        H,
        size,
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(22, 30, 39),
    )
    return dict(
        image=Image.fromarray(dst),
        points=pts @ M.T + H[:, 2],
        R=R,
        M=H,
        ipd=np.linalg.norm(v),
    )


def compare(keys, whole=(), tag=None):
    rows = []
    for k in keys:
        d = aligned(k, k in whole)
        rows.append(d["image"])
        p = d["points"]
        if k == keys[0]:
            origin = p.copy()
        idx = [
            168,
            6,
            4,
            2,
            33,
            133,
            362,
            263,
            61,
            291,
            0,
            17,
            152,
            98,
            327,
            197,
            195,
            1,
        ]
        r = np.linalg.norm(origin[idx] - p[idx], axis=1) * 63 / 182.0
        print(
            k,
            "ipd",
            round(d["ipd"]),
            "ypr",
            d["R"].round(1),
            "mm",
            np.percentile(r, [50, 90]).round(2),
            "eye/lip/chin",
            ((p[[0, 152], 1] - p[468, 1]) * 63 / 182.0).round(1),
        )
    if tag:
        save(board([rows], [keys], "Nessa     /     Anchored to pupils", 588), tag)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("keys", nargs="+")
    cli.add_argument("--full", nargs="*", default=[])
    a = cli.parse_args()
    compare(a.keys, a.full, a.tag)
