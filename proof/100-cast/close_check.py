"""Evaluate the extra H3 detail in the original window's coordinates."""

from cache100 import verify, read, folder, proof, digest, valid, pin, write, REVIEW
from frequency import blur, contrast, band, remap
from sheet import board, save
from PIL import Image
import numpy as np
import cv2
import argparse


def grey(a):
    return cv2.cvtColor(np.asarray(a), cv2.COLOR_RGB2GRAY).astype("f")


def coarse_flow(a, b):
    # A quarter-resolution symmetric correspondence is independent of fine bands.
    h, w = a.shape
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    uv = np.stack([x, y], 2).astype("f")
    size = (w // 4, h // 4)
    factor = np.array((w, h), dtype="f") / size
    images = [
        cv2.resize(blur(k, 2.4), size, interpolation=cv2.INTER_AREA) for k in (a, b)
    ]

    def flow(src, dst):
        f = cv2.calcOpticalFlowFarneback(src, dst, None, 0.5, 3, 17, 5, 7, 1.5, 0)
        return cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) * factor

    forward = flow(*images)
    reverse = flow(*images[::-1])
    residual = np.linalg.norm(forward + remap(reverse, uv + forward), axis=2)
    return (uv + forward).astype("f"), np.linalg.norm(forward, axis=2), residual


def match(source, key, part, height=1.71):
    original = verify(source)
    design = verify(key)
    info = read(folder(source) / "inspection.json")
    graph = read(pin(key))
    i = graph["raw" + part]["inputs"]
    rect = [i["x"], i["y"], i["x"] + i["width"], i["y"] + i["height"]]
    if (
        rect != info["boxes"][part]
        or info["source"] != original["sha"]
        or read(folder(key) / "plan.json")["inputs"] != {source: original["sha"]}
    ):
        raise ValueError("Check capture registration")
    a = proof(source).crop(rect)
    b = proof(key)
    if a.width * b.height != a.height * b.width:
        raise ValueError("Aspect mismatch")
    low = b.resize(a.size, Image.Resampling.LANCZOS)
    A, B = map(grey, (a, low))
    uv, motion, err = coarse_flow(A, B)
    # Derive a common interior solely for statistics. It never gates model inputs.
    from calipers import measure

    _, inside, _ = measure(source)
    scale = (
        height * 1000 / (np.ptp(np.where(inside)[0]) * info["size"][1] / len(inside))
    )
    projected = Image.fromarray(inside.astype("u1")).resize(
        info["size"], Image.Resampling.NEAREST
    )
    active = (
        cv2.distanceTransform(np.asarray(projected.crop(rect)), cv2.DIST_L2, 5) > 18
    )
    yy, xx = np.nonzero(active)
    if len(yy) < 10000:
        raise ValueError("Too little projected surface")
    keep = active & (err < 1.0) & (motion < 24)
    enough = bool(keep.sum() >= 0.5 * active.sum())
    src = contrast(A)
    dst = contrast(B)
    before = band(src[active], dst[active])
    after = band(src[keep], remap(dst, uv)[keep])
    normalized = motion[active] * scale
    rec = dict(
        body=original["sha"],
        support=enough,
        detail=design["sha"],
        rect=rect,
        keep=round(float(keep.sum() / active.sum()), 4),
        mm_per_pixel=scale,
        motion_mm=np.percentile(normalized, [50, 90, 99]).round(3).tolist(),
        raw=before,
        coarse_registered=after,
    )
    print(
        part, rec["motion_mm"], rec["keep"], before["corr"], after["corr"], flush=True
    )
    return rec, a, b


def main(source, items, tag):
    info = {}
    rows = []
    captions = []
    for p in items:
        part, job = p.split("=")
        result, a, b = match(source, valid(job), part)
        info[part] = result
        rows.append([a, b])
        captions.append(
            [part + "     ·     body crop " + str(a.width), "H3   ·   " + str(b.width)]
        )
    save(board(rows, captions, "Nessa    /    Same field of view", 408), tag)
    write(REVIEW / (tag + ".json"), info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=valid)
    cli.add_argument("tag", type=valid)
    cli.add_argument("items", nargs="+")
    a = cli.parse_args()
    main(a.source, a.items, a.tag)
