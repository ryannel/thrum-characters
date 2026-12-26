"""Compare saved predictions at the same camera. The two derived layers are optional."""

import json
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from krea_full import HOME, OUT, digest, bank, smooth
from depth import matte
from h3_front_bias import bend, compare_spots, contrast
from h3_metrics import angle, unit
from h3_relief_check import spots


def read(name):
    return json.loads((OUT / name).read_bytes())


def validate():
    fields = read("fields.json")
    controls = read("controls.json")
    box = fields["regions"]["_face"]["box"]
    if not (
        digest(OUT / "image.png") == fields["image"] == controls["reference"]
        and box == controls["box"]
        and digest(OUT / "fields.npz") == fields["sha256"]
        and digest(OUT / "controls.npz") == (OUT / "controls.sha").read_text()
        and all(
            digest(OUT / (name + ".png")) == sha
            for name, sha in controls["crops"].items()
        )
    ):
        raise ValueError("Check exposure, controls and saved observations")
    return fields, box


def layers(base, tests, box):
    # Bring the offset prediction back to the image with an exact crop transform.
    # No face or depth alignment. Comparisons are inside the common support.
    transform = np.float32(
        [[1, 0, 4 * 768 / (box[2] - box[0])], [0, 1, 4 * 1024 / (box[3] - box[1])]]
    )
    other = cv2.warpAffine(
        base["normal_offset"], transform, (768, 1024), borderMode=cv2.BORDER_REPLICATE
    )
    return dict(
        raw=unit(base["normal_face"]),
        displaced=unit(other),
        soft=unit(base["normal_soft"]),
        gradient=unit(tests["normal_gradient"]),
        balanced=unit(tests["normal_flatview"]),
        pigment=unit(tests["normal_skincolour"]),
    )


def patches(box, frame):
    x0, y0, x1, y1 = box
    yy, xx = np.indices((1024, 768), dtype="f")
    x = x0 + (xx + 0.5) * (x1 - x0) / 768
    y = y0 + (yy + 0.5) * (y1 - y0) / 1024

    # Preserve the edges of the nostrils, lips, eyelids and ears in both variants.
    def oval(cx, cy, w, h):
        return ((x - cx) / w) ** 2 + ((y - cy) / h) ** 2

    eyes = np.minimum(oval(2670, 870, 137, 93), oval(2973, 870, 137, 93)) < 1
    nose = oval(2834, 1023, 145, 151) < 1
    lips = oval(2833, 1184, 196, 108) < 1
    broad = oval(2823, 756, 304, 472) < 1
    upper = (oval(2823, 603, 290, 295) < 1) & (y < 785)
    cheeks = (np.minimum(oval(2626, 1020, 87, 121), oval(3020, 1020, 87, 121)) < 1) & ~(
        eyes | nose | lips
    )
    photo = np.asarray(
        frame.crop(box).resize((768, 1024), Image.Resampling.BOX), dtype=float
    )
    ring = contrast(photo, 5)
    ft = ring[:, :, 1]
    centres = (
        (ft > 7) & (ft - ring[:, :, 0] > 1) & (ft == ndimage.maximum_filter(ft, 9))
    )
    return dict(
        face=broad, eyes=eyes, nose=nose, mouth=lips, upper=upper, cheeks=cheeks
    ), centres & cheeks


def suppress(n, eligible, protected, scale=4.2):
    # Constrain the low-pass to broad exposed skin, and fade to the unchanged
    # measurement at every protected feature. Do not inpaint an excluded field.
    taper = cv2.distanceTransform(
        np.uint8(eligible & ~protected), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    weight = smooth((taper - 3) / 12)
    normal = unit(cv2.GaussianBlur(n, (0, 0), scale))
    m = weight > 0
    result = n.copy()
    result[m] = unit((n + (normal - n) * weight[:, :, None]))[m]
    return result, weight


def shade(n, mask, light):
    direction = np.array(light, "f")
    brightness = np.clip(n @ (direction / np.linalg.norm(direction)), -0.24, 1)
    return np.uint8(np.clip((brightness * 145 + 90) * mask + 35 * (1 - mask), 0, 255))


def summary(a):
    return [round(float(x), 4) for x in np.percentile(a, [50, 95])]


def run():
    info, box = validate()
    with np.load(OUT / "fields.npz") as base, np.load(OUT / "controls.npz") as tests:
        samples = layers(base, tests, box)
    frame = Image.open(OUT / "image.png").convert("RGB")
    prior = np.asarray(Image.open(OUT / "outline.png")) > 127
    original = matte.trace(np.asarray(frame), prior)
    edge = Image.fromarray(original.alpha)
    edge.save(OUT / "traced.png")
    del prior, original
    mask = (
        np.asarray(
            edge.crop(box).resize((768, 1024), Image.Resampling.LANCZOS), dtype="f"
        )
        / 255.0
    )
    areas, check = patches(box, frame)
    protected = areas["eyes"] | areas["mouth"] | areas["nose"]
    eligible = (
        np.asarray(
            Image.open(OUT / "valid.png")
            .crop(box)
            .resize((768, 1024), Image.Resampling.BOX)
        )
        >= 254
    )
    selected = spots(OUT / "image.png", box)
    raw = samples["raw"]
    candidate, weight = suppress(raw, eligible, protected)
    if np.any(candidate[protected] != raw[protected]):
        raise ValueError("Feature mask failed")
    samples["limited"] = candidate
    result = {}
    cards = []
    for key, n in samples.items():
        delta = angle(n, raw)
        delta[np.all(n == raw, axis=2)] = 0
        metric = bend(n)
        result[key] = dict(
            angles={k: summary(delta[m]) for k, m in areas.items()},
            forehead=compare_spots(metric, selected),
            cheek=compare_spots(metric, check),
        )
        if key in ("raw", "limited"):
            display = np.uint8(
                np.clip(
                    (n + 1) * 127.5 * mask[:, :, None] + 35 * (1 - mask[:, :, None]),
                    0,
                    255,
                )
            )
            Image.fromarray(display).save(OUT / ("normal-" + key + ".png"))
            side = Image.fromarray(shade(n, mask, (1, 0.48, 0.21)))
            side.save(OUT / ("relief-" + key + ".png"))
            cards.append(side.crop((154, 77, 616, 428)))
    pair = Image.new("L", (930, 351), 26)
    for pic, x in zip(cards, (0, 468)):
        pair.paste(pic, (x, 0))
    pair.save(HOME / "follow" / "forehead.png")
    # Explicit, separate floating-point asset. Retain all original measurements.
    np.savez_compressed(
        OUT / "proposal.npz",
        cameraNormals=candidate,
        filterWeight=weight,
        inFrame=mask >= 0.5,
        box=np.int32(box),
    )
    (OUT / "sensitivity.json").write_bytes(bank.encode(result))
    for k, r in result.items():
        print(k, r["angles"]["eyes"], r["forehead"]["centre"], r["cheek"]["centre"])
    return result


if __name__ == "__main__":
    run()
