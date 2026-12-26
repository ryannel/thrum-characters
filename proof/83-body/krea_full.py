"""Reassemble registered Krea windows. Spatial frequencies are inferred, never measurements."""

import cv2
import numpy as np
from PIL import Image
from krea_register import ROI, guide
from krea_plate import grid
from krea_review import verify, HOME, bank, digest, publish, report, distance, TARGET
from krea_face import smooth
from krea_portrait import read

OUT = HOME / "front"
DIM = (5632, 8448)


def pixels(name):
    verify(name)
    return np.array(Image.open(HOME / (name + ".png")).convert("RGB"))


def register(samples):
    # Retain low frequencies of the source. Reduce only the excess small
    # spots and age lines added by re-sampling, and preserve the aperture.
    raw, mask, _ = guide("studybald")
    total = raw.astype("f")
    for src, weight in samples:
        q, m, _ = guide(src)
        delta = q.astype("f") - raw
        total += weight * (delta - 0.74 * cv2.GaussianBlur(delta, (0, 0), 12))
    y, x = np.indices(mask.shape, dtype="f")
    y = (y + 0.5) / 4 + ROI[1] - 0.5
    x = (x + 0.5) / 4 + ROI[0] - 0.5
    # The macro exposure covers [128,896) x [292,932) of the portrait.
    # Use it to soften the rebuilt corner of each eye. The low-frequency
    # exposure and the pupil locations stay with the single original.
    from krea_register import ANCHOR, SPAN, EYES

    rx = (x - EYES[0]) * ANCHOR[2] / SPAN + ANCHOR[0]
    ry = (y - EYES[1]) * ANCHOR[2] / SPAN + ANCHOR[1]
    macro = cv2.remap(
        pixels("eyeglance"),
        (rx - 128) * 2 + 0.5,
        (ry - 292) * 2 + 0.5,
        cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REPLICATE,
    )
    weight = smooth(
        (1 - ((np.abs(rx - 512) - 121) / 102) ** 2 - ((ry - 603) / 58) ** 2) / 0.62
    )
    diff = macro.astype("f") - total
    total += (
        0.69 * weight[:, :, None] * (diff - 0.58 * cv2.GaussianBlur(diff, (0, 0), 11))
    )
    # Smooth the throat illumination, using the measured neckline and no
    # change below it. A separate colour pass removes the residual shading.
    amp = (
        np.exp(-0.5 * ((y - 388) / 13) ** 2)
        + 0.55 * np.exp(-0.5 * ((y - 346) / 8) ** 2)
    ) * mask
    total += amp[:, :, None] * [18, 17, 17]
    return np.uint8(np.clip(total + 0.5, 0, 255))


def tile_residual(source, patch):
    # Keep the outline and colour of the global shot. The local sample only
    # contributes fine frequencies. Reject large displacements at edges.
    a = source.astype("f")
    b = patch.astype("f")
    delta = b - a
    low = cv2.GaussianBlur(delta, (0, 0), 6)
    err = np.max(abs(low), axis=2)
    confidence = smooth((32 - err) / 22)
    predicted = np.clip(delta - low, -26, 26)
    return predicted * confidence[:, :, None], float(np.mean(confidence < 0.5))


def tiles(base, hand=1, foot=1):
    accum = np.zeros_like(base, dtype="f")
    mass = np.zeros(base.shape[:2], dtype="f")
    records = {}
    for name, box, prompt in grid():
        if name.startswith("zoomhand"):
            name = "zoomhand" + str(hand)
        if name.startswith("zoomfoot"):
            name = "zoomfoot" + str(foot)
        patch = pixels(name)
        actual = read(name)
        k = actual["local"]["inputs"]
        x, y, a, b = box
        if [k["x"], k["y"], k["width"], k["height"]] != [x, y, a - x, b - y] or actual[
            "init"
        ]["inputs"]["image"] != "studyrigfull.png":
            raise ValueError(name)
        area = np.s_[y * 4 : b * 4, x * 4 : a * 4]
        region = base[area]
        if region.shape != patch.shape:
            raise ValueError(name)
        high, lost = tile_residual(region, patch)
        u = np.minimum(np.arange(patch.shape[0]), np.arange(patch.shape[0])[::-1])
        factor = smooth(u / 192).astype("f")
        weight = np.outer(factor, factor)
        accum[area] += high * weight[:, :, None]
        mass[area] += weight
        records[name] = dict(
            box=list(box), photo=digest(HOME / (name + ".png")), rejected=round(lost, 6)
        )
    for j in range(0, len(base), 384):
        region = np.s_[j : j + 384]
        rgb = (
            base[region].astype("f")
            + accum[region] / np.maximum(0.5, mass[region])[:, :, None]
        )
        base[region] = np.uint8(np.clip(rgb + 0.5, 0, 255))
    return records


def shot(samples, detail=True):
    base = np.array(
        Image.fromarray(pixels("rigfull")).resize(DIM, Image.Resampling.LANCZOS)
    )
    tile_info = tiles(base) if detail else {}
    head = register(samples)
    x, y, a, b = ROI
    target = base[y * 4 : b * 4, x * 4 : a * 4]
    # Fade into the unchanged base on background and lower collar.
    v, u = np.indices(target.shape[:2], dtype="f")
    blend = (
        smooth(np.minimum(u, target.shape[1] - 1 - u) / 156)
        * smooth(v / 138)
        * smooth((target.shape[0] - 1 - v) / 218)
    )
    # Keep body-window detail on the shirt. The neck/shoulder junction is the
    # only foreground transition, all facial information comes from the head.
    blend *= 1.0 - smooth((v - 1430) / 180) * smooth((np.abs(u - 768) - 260) / 125)
    target[:] = np.uint8(
        np.clip(target + (head.astype("f") - target) * blend[:, :, None] + 0.5, 0, 255)
    )
    return base, tile_info


def export(name, pixels, recipe):
    path = HOME / (name + ".png")
    if path.with_suffix(".sent").exists():
        raise ValueError(f"Protect original Krea exposure {name}")
    Image.fromarray(pixels).save(path, compress_level=3)
    row = report(path)
    row.update(photo=digest(path), recipe=recipe)
    if row.get("face"):
        row["distance"] = distance(report(TARGET, True)["face"], row["face"])
    row["key"] = publish(name, {"Front": name}, {name: row})
    (HOME / (name + ".review")).write_bytes(bank.encode(row))
    print(
        name,
        row["key"],
        row.get("distance"),
        (row.get("face") or {}).get("pupil"),
        row.get("light"),
        row.get("neck"),
    )
    return row
