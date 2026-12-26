"""Camera-locked assembly of independent full-frame and macro passes.

No part of one generated viewing direction is used to bootstrap another.
Never promote the assembly, guide or estimates to a signed capture.
"""

import numpy as np
from PIL import Image
import cv2

from krea_camera import HOME, CAMERAS, read, project
from krea_full import tile_residual, pixels, smooth, DIM
from krea_windows import support
from krea_review import digest, bank, verify
from krea_consistency import silhouette, overlap
from krea_repeat import OUT


def native(view):
    x, y, a, b = project(view, True)[2]
    return (x, max(0, y), a, b - min(y, 0))


def feather(width, border):
    d = np.arange(width, dtype="f")
    return smooth(np.minimum(d, d[::-1]) / border)


def mix_tiles(base, view):
    name = "cycle" + view
    mask = support(name, view)
    record = bank.read(HOME / "windows" / (name + ".json"))
    if record["photo"] != digest(HOME / (name + ".png")) or base.shape != (
        *DIM[::-1],
        3,
    ):
        raise ValueError(name)
    accum = np.zeros_like(base, dtype="f")
    mass = np.zeros(base.shape[:2], dtype="f")
    evidence = {}
    for job, box in record["jobs"].items():
        photo = pixels(job)
        g = read(job)
        x, y, a, b = box
        q = g["local"]["inputs"]
        if (
            [q["x"], q["y"], q["width"], q["height"]] != [x, y, a - x, b - y]
            or g["init"]["inputs"]["image"] != "study" + name + ".png"
            or verify(job)["inputs"]["study" + name + ".png"] != record["photo"]
        ):
            raise ValueError("Check window on " + job)
        area = np.s_[y * 4 : b * 4, x * 4 : a * 4]
        if photo.shape != base[area].shape:
            raise ValueError("Wrong camera scale")
        residue, lost = tile_residual(base[area], photo)
        weights = np.outer(feather(photo.shape[0], 128), feather(photo.shape[1], 128))
        accum[area] += residue * weights[:, :, None]
        mass[area] += weights
        evidence[job] = dict(
            photo=digest(HOME / (job + ".png")), rejected=round(lost, 6)
        )
    # Restrict the coverage claim to the non-portrait foreground. Count even
    # subpixel holes. This measures geometric coverage, not detail retention.
    fg = cv2.resize(mask.astype("uint8"), DIM, interpolation=cv2.INTER_NEAREST) > 0
    missing = int((fg & (mass < 0.01)).sum())
    if missing:
        raise ValueError(f"{view}: {missing} foreground pixels without a window")
    sq = 0.0
    for j in range(0, len(base), 300):
        roi = np.s_[j : j + 300]
        delta = accum[roi] / np.maximum(0.5, mass[roi])[:, :, None]
        sq += float(np.sum(delta[fg[roi]] ** 2, dtype=np.float64))
        base[roi] = np.uint8(np.clip(base[roi] + delta + 0.5, 0, 255))
    return dict(
        records=evidence,
        support=int(fg.sum()),
        missing=missing,
        rms=round(float(np.sqrt(sq / max(1, 3 * fg.sum()))), 5),
    )


def scaled_head(view, size, prefix="detail"):
    x, y, a, b = native(view)
    k = size[0] / DIM[0]
    if abs(size[1] / DIM[1] - k) > 1e-6:
        raise ValueError("Aspect ratio")
    rect = tuple(round(i * k) for i in [x, y, a, b])
    source = Image.fromarray(pixels(prefix + view))
    return rect, np.asarray(
        source.resize((rect[2] - rect[0], rect[3] - rect[1]), Image.Resampling.LANCZOS)
    )


def replace(base, view, head, rect):
    x, y, a, b = rect
    crop = base[y:b, x:a]
    if crop.shape != head.shape:
        raise ValueError("Scale changed at " + view)
    h, w = crop.shape[:2]
    weights = np.outer(feather(h, 0.07 * h), feather(w, 0.075 * w))
    weights *= smooth(np.arange(h - 1, -1, -1, dtype="f") / 0.14 / h)[:, None]
    before = silhouette(crop)
    after = silhouette(head)
    # Keep the actual backdrop. The local head can have a different grey
    # level and replacing the whole rectangle would leave a bright box.
    edge = w / 310
    band = int(np.ceil(2 * edge)) * 2 + 1
    subject = cv2.dilate(np.float32(before | after), np.ones((band, band), "uint8"))
    weights *= cv2.GaussianBlur(subject, (0, 0), 1.2 * edge)
    stats = dict(
        box=list(rect),
        iou=overlap(before, after),
        centerVisible=int(((weights > 0.975) & after).sum()),
    )
    bg = ~(before | after)
    if bg.sum() > h * w * 0.05:
        delta = np.median(crop[bg], axis=0) - np.median(head[bg], axis=0)
        mask = cv2.GaussianBlur(np.float32(~after), (0, 0), 1.4 * edge)
        head = np.clip(head + mask[:, :, None] * delta.astype("f"), 0, 255)
    # Preserve the edges of the photograph and overlap at the collar.
    crop[:] = np.uint8(
        np.clip(crop + (head.astype("f") - crop) * weights[:, :, None] + 0.5, 0, 255)
    )
    return stats


def matched(view, other=False, repeat=False, scale=1):
    """Repeatable method on both controls, separate from the 4x texture pass."""
    source = ("cycleb" if other else "cycle") + ("again" if repeat else "") + view
    label = ("re" if repeat else "") + ("newcut" if other else "detail")
    base = pixels(source)
    if scale != 1:
        base = np.asarray(
            Image.fromarray(base).resize(
                (base.shape[1] * scale, base.shape[0] * scale), Image.Resampling.LANCZOS
            )
        ).copy()
    rect, head = scaled_head(view, base.shape[1::-1], label)
    row = replace(base, view, head, rect)
    return base, row


def export(name, array):
    path = HOME / (name + ".png")
    if path.with_suffix(".sent").exists() or any(s in name for s in ["/", "."]):
        raise ValueError("Protect original images")
    Image.fromarray(array).save(path, compress_level=3)
    return digest(path)


def build(view):
    if view not in CAMERAS[1:]:
        raise ValueError("Use krea_front.py for the portrait front")
    OUT.mkdir(exist_ok=True)
    name = "cycle" + view
    base = np.array(Image.fromarray(pixels(name)).resize(DIM, Image.Resampling.LANCZOS))
    tiles = mix_tiles(base, view)
    rect, head = scaled_head(view, DIM)
    join = replace(base, view, head, rect)
    photo = export("shape" + view, base)
    row = dict(
        base=verify(name)["photo"],
        detail=verify("detail" + view)["photo"],
        tiles=tiles,
        join=join,
        shape=photo,
    )
    (OUT / ("shape" + view + ".json")).write_bytes(bank.encode(row))
    print(view, photo, join, tiles["rms"], flush=True)
    return row


if __name__ == "__main__":
    for key in CAMERAS[1:]:
        build(key)
