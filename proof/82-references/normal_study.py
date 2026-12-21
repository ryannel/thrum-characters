"""Measure depth derivatives against held directions and independently predicted fields."""

import json
import cv2
import numpy as np
from slopes import estimate, plane
from measure import cell
from bank import read, LOCK, verify, sources, layout
from fields import correct
from PIL import Image


def metrics(a, b, mask):
    d = np.einsum("ijk,ijk->ij", a, b)
    ok = mask & (np.linalg.norm(b, axis=2) > 0.1)
    angle = np.degrees(np.arccos(np.clip(d[ok], -1, 1)))
    return dict(
        n=int(ok.sum()),
        within=round(float((angle <= 25).sum() / max(1, mask.sum())), 5),
        median=round(float(np.median(angle)), 2),
        p90=round(float(np.percentile(angle, 90)), 2),
    )


def score(z, mask, scale, normals):
    # Evaluate interior as well as silhouette, depth edges and overlaps.
    def test(n):
        interior = (
            cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5) > scale * 0.015
        )
        return dict(
            all=metrics(normals, n, mask), interior=metrics(normals, n, interior)
        )

    return dict(
        line6=test(estimate(z, mask, scale, max(3, round(scale * 0.006)))[0]),
        **{
            f"plane{sigma}": test(plane(z, mask, scale, sigma * 0.001)[0])
            for sigma in (3, 6, 9, 12, 18)
        },
    )


def controls():
    from control import design, observe

    for label in ["A", "B"]:
        cfg = design(label)
        cfg["cameras"] = [
            k
            for k in cfg["cameras"]
            if k["name"] in ["Front", "Left", "Check A", "Check B"]
        ]
        cfg["pixels"] = [940, 1200]
        for o, _, _ in observe(cfg):
            quantised = np.rint(o.z * 224) / 224
            yield (
                label + " " + o.name,
                score(quantised, o.valid, o.camera.scale, o.normal),
            )


def predicted(role):
    name = "orla"
    spec = read(LOCK)[name][role]
    verify(name, role, spec)
    grid, labels = layout(role)
    paths = sources(name, role)
    with Image.open(paths["depth"]) as d, Image.open(paths["normal"]) as n:
        for i, k in enumerate(labels):
            if k not in ["Front", "Left", "Rear", "R 45"]:
                continue
            box = cell(d, i, grid)
            gray = np.asarray(d.crop(box).convert("RGB")).astype("f").mean(2)
            v = gray > 8
            scale = np.ptp(np.nonzero(v)[0]) / spec["height"]
            raw = correct(np.asarray(n.crop(box).convert("RGB")), spec["axes"])
            vectors = (raw.astype("f") - 127.5) * np.array([-1, 1, 1], "f")
            vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
            yield k, score((gray - 128) / 224, v & (raw[:, :, 2] > 96), scale, vectors)


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                known=dict(controls()),
                **{
                    role: dict(predicted(role))
                    for role in ["zonemaps", "recutmaps", "half"]
                },
            ),
            indent=2,
        )
    )
