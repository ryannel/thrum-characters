"""Look for recovered garment seams, lost contours and over-smoothing on one fixed input."""

import json
import cv2
import numpy as np
from PIL import Image
from bank import LOCK, read, sources, verify
from measure import cell, CARDINAL, component, skin, iou


def fields(raw, kind):
    if kind == "normal":
        vectors = raw.astype("f") - 127.5
        return vectors / np.linalg.norm(vectors, axis=2, keepdims=True), raw[
            :, :, 2
        ] > 96
    gray = raw.astype("f").mean(2)
    return gray, gray > 8


def changes(field, kind, gap):
    a = field[:-gap]
    b = field[gap:]
    if kind == "normal":
        return np.degrees(np.arccos(np.clip(np.einsum("ijk,ijk->ij", a, b), -1, 1)))
    return np.abs(a - b)


def compare(rgb, raws, kind):
    mask, (x, y, w, h), _ = component(rgb)
    gap = round(h * 0.004)
    # Pairs straddling a skin/blue transition. Include the interior of the
    # torso only, away from armpits, hands, silhouettes and leg separation.
    xx = np.arange(mask.shape[1])
    yy = np.arange(mask.shape[0])
    band = np.abs(xx - x - w / 2) < h * 0.06
    trunk = band[None, :] & ((yy >= y + 0.22 * h) & (yy < y + 0.51 * h))[:, None]
    inside = cv2.erode(
        (trunk & mask).astype("uint8"), np.ones((7, 7), np.uint8)
    ).astype(bool)
    warm = skin(rgb, mask)
    edges = warm[:-gap] != warm[gap:]
    field = [fields(a, kind) for a in raws]
    common = inside.copy()
    for _, valid in field:
        common &= valid
    both = common[:-gap] & common[gap:]
    nearby = cv2.dilate(
        edges.astype("uint8"), np.ones((6 * gap + 1, 1), np.uint8)
    ).astype(bool)
    zones = {
        "edge": edges & both,
        "adjacent": nearby & ~edges & both,
        "interior": ~nearby & both,
    }
    result = dict(gap=gap, counts={k: int(v.sum()) for k, v in zones.items()})
    for variant, (value, valid) in zip(["baseline", "smooth"], field):
        jump = changes(value, kind, gap)
        result[variant] = dict(
            iou=round(iou(valid, mask), 5),
            **{
                k: np.percentile(jump[use], [50, 90, 99]).round(3).tolist()
                for k, use in zones.items()
            },
        )
    return result


def study():
    specs = read(LOCK)["orla"]
    for role in ["swim", "smooth"]:
        verify("orla", role, specs[role])
    assert specs["swim"]["files"]["colour"] == specs["smooth"]["files"]["colour"]
    report = {}
    for kind in ("normal", "depth"):
        sheets = [
            Image.open(sources("orla", role)[kind]) for role in ("swim", "smooth")
        ]
        with Image.open(sources("orla", "swim")["colour"]) as im:
            for angle in ("Front", "Rear"):
                crop = cell(im, CARDINAL.index(angle), (4, 1))
                rgb = np.asarray(im.crop(crop).convert("RGB"))
                raws = [np.asarray(s.crop(crop).convert("RGB")) for s in sheets]
                report.setdefault(angle, {})[kind] = compare(rgb, raws, kind)
        for s in sheets:
            s.close()
    return report


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
