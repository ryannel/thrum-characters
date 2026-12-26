"""Inspect predicted camera normals and the cost of increasing image magnification.

The masks denote repeatable measurements under a small shift, not ground truth.
No sculpt, material or signed reference is written here.
"""

from zipfile import ZipFile, ZipInfo
import numpy as np
from PIL import Image
import cv2
from scipy import ndimage
from krea_multi import CAMERAS, OBS, HOME, bank, digest, validate
from krea_surface import (
    angle,
    unit,
    bend,
    contrast,
    compare_spots,
    shade,
    spots,
)
from krea_consistency import silhouette
from krea_trial import link
from krea_review import publish
from krea_repeat import VIEWS10


def field_in_window(values, source, desired):
    """Move a field by its recorded half-pixel camera transform. No image fitting."""
    x, y, a, b = source["box"]
    left, top, right, bottom = desired["box"]
    u, v = desired["size"]
    w, h = source["size"]
    if values.shape[:2] != (h, w):
        raise ValueError("Check input field")
    rows, cols = np.indices((v, u), dtype="f")
    X = ((cols + 0.5) * (right - left) / u + left - x) * w / (a - x) - 0.5
    Y = ((rows + 0.5) * (bottom - top) / v + top - y) * h / (b - y) - 0.5
    inside = (X >= 0) & (X < w - 1) & (Y >= 0) & (Y < h - 1)
    return cv2.remap(
        values, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ), inside


def stats(a):
    if not len(a):
        return None
    if not np.all(np.isfinite(a)):
        raise ValueError("Undefined difference")
    return dict(
        p50p90p99=np.percentile(a, [50, 90, 99]).round(4).tolist(), n=int(len(a))
    )


def assembly(data, regions):
    """Quantify native high-magnification panels. Keep disagreements visible."""
    head = regions["head"]
    w, h = head["size"]
    accum = np.zeros((h, w, 3), "f")
    mass = np.zeros((h, w), "f")
    rough = np.zeros_like(mass)
    overlaps = []
    for i in range(2):
        for j in range(2):
            key = f"close{i}{j}"
            crop = regions[key]
            raw = data["normal_" + key]
            shifted, valid = field_in_window(
                data["normal_" + key + "shift"], regions[key + "shift"], crop
            )
            y, x = np.indices((h, w), dtype="f")
            border = np.minimum(np.minimum(x, w - x - 1), np.minimum(y, h - y - 1))
            weight = (valid * np.minimum(border / 90.0, 1.0)).astype("f")
            moved, good = field_in_window(weight, crop, head)
            n, _ = field_in_window(raw, crop, head)
            error, _ = field_in_window(angle(unit(raw), unit(shifted)), crop, head)
            wgt = moved * good
            match = (wgt > 0.65) & (mass > 0.65)
            if match.any():
                overlaps.extend(angle(unit(accum), unit(n))[match].tolist())
            mass += wgt
            rough += error * wgt
            accum += n * wgt[:, :, None]
    return unit(accum), mass > 0.5, rough / np.maximum(0.001, mass), stats(overlaps)


def mask_areas(photo, view, head):
    data = np.array(
        photo.crop(head["box"]).resize(head["size"], Image.Resampling.LANCZOS)
    )
    subject = silhouette(data)
    erode = (
        cv2.distanceTransform(np.uint8(subject), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        > 12
    )
    red, green, blue = cv2.split(data.astype("f"))
    # Select broad likely skin and avoid dark edges. The exclusions also
    # keep the analysis away from the border of an overlapping shoulder.
    skin = erode & (red - blue > 25) & (green - blue > 4) & (red > 133)
    skin = cv2.erode(skin.astype("uint8"), np.ones((13, 13), np.uint8)) > 0
    skin[:20] = skin[-20:] = False
    skin[:, :20] = skin[:, -20:] = False
    if view == "front":
        chosen = spots(HOME / "shapeview.png", head["box"])
    else:
        area = contrast(data.astype("f"), 5)
        score = area[:, :, 1]
        chosen = (
            skin
            & (score > 7)
            & (score - area[:, :, 0] > 1)
            & (score == ndimage.maximum_filter(score, 9))
        )
    return subject, skin, chosen


def compare(view, row, photo, data):
    r = row["regions"]
    head = r["head"]
    base = unit(data["normal_head"])
    offset, ok = field_in_window(data["normal_offset"], r["offset"], head)
    coarse, ok2 = field_in_window(data["normal_body"], r["body"], head)
    subject, skin, spots_mask = mask_areas(photo, view, head)
    use = skin & ok & ok2 & (base[:, :, 2] > 0.35)
    stable = angle(base, unit(offset))
    scale = angle(base, unit(coarse))
    if not np.any(use):
        raise ValueError("Empty region")

    def pigment(field):
        if not np.any(spots_mask):
            return None
        return compare_spots(bend(field), spots_mask)

    report = dict(
        jitter=stats(stable[use]),
        bodyHead=stats(scale[use]),
        valid=int(use.sum()),
        spots=pigment(base),
        area=int(subject.sum()),
    )
    glare = (stable > 4.0) | (scale > 15.0)
    accept = use & ~glare
    # This mask tests framing sensitivity only. Pigment remains a potential
    # false positive under a shift. Do not equate acceptance with accuracy.
    report["consistent"] = int(accept.sum())
    layers = dict(
        normal=base,
        offsetError=stable,
        scaleError=scale,
        foreground=subject,
        consistent=accept,
    )
    if "close00" in r:
        detail, good, delta, overlap = assembly(data, r)
        change = angle(base, detail)
        both = use & good
        report.update(
            magnified=stats(change[both]),
            shiftedMagnified=stats(delta[both]),
            magnifiedSpots=pigment(detail),
            overlap=overlap,
        )
        layers.update(macro=detail, macroSupport=good, macroError=change)
    return report, layers


def save_image(name, pic):
    with_image = HOME / (name + ".png")
    if with_image.with_suffix(".sent").exists():
        raise ValueError("Protected original")
    Image.fromarray(pic).save(with_image, compress_level=3)
    return dict(photo=digest(with_image), size=list(pic.shape[1::-1]))


def diagnostics(view, info):
    validated = validate(view, info, OBS)
    row = info["images"][view]
    with (
        Image.open(HOME / (row["name"] + ".png")) as photo,
        np.load(OBS / (view + ".npz")) as data,
    ):
        if digest(HOME / (row["name"] + ".png")) != row["sha256"]:
            raise ValueError(view)
        report, fields = compare(view, row, photo, data)
    result = {}
    supported = fields["foreground"]
    for name in ("normal", "macro"):
        if name in fields:
            keep = supported if name == "normal" else supported & fields["macroSupport"]
            rgb = np.uint8(np.clip((fields[name] + 1.0) * 127.5, 0, 255))
            rgb[~keep] = 35
            result[name] = save_image("sensor" + name + view, rgb)
            grey = shade(fields[name], keep, (0.86, 0.31, 0.36))
            result[name + "light"] = save_image("sensor" + name + "light" + view, grey)
    for name in ("offsetError", "scaleError", "macroError"):
        if name in fields:
            error = fields[name]
            palette = np.array(
                [[30, 51, 59], [29, 134, 144], [234, 195, 102], [235, 85, 87]], "uint8"
            )
            colour = palette[np.searchsorted([1.0, 4.0, 12.0], error)]
            colour[~supported] = 35
            result[name] = save_image("sensor" + name + view, colour)
    result["consistent"] = save_image(
        "sensorconsistent" + view, np.uint8(fields["consistent"]) * 255
    )
    return dict(results=report, previews=result, receipt=validated)


def views(rows):
    keys = {}
    for k in (
        "normal",
        "normallight",
        "offsetError",
        "scaleError",
        "macro",
        "macrolight",
        "macroError",
        "consistent",
    ):
        names = {}
        stats = {}
        for label, v in zip(VIEWS10, CAMERAS):
            if k not in rows[v]["previews"]:
                continue
            n = "sensor" + k + v
            names[label] = n
            shape = rows[v]["previews"][k]
            stats[n] = dict(**shape, focus={"Face": [384, 512, 1024]})
        keys[k] = publish("krea-" + k, names, stats)
    return keys


NOTES = """Krea 2 Turbo · camera-space observations · research originals

The camera field file for each view contains normals and predicted point
coordinates at two scales. Each array uses row, column, xyz channel order.
cameras.json gives half-open rectangles [left, top, right, bottom) on the
5632 x 8448 shape photograph and output size [width, height]. The full
field is 682 x 1023. Normal and point maps of the head are 768 x 1024.
The offset crop moves the head box by four output pixels in each axis.
These float32 predictions retain all returned pixels, including background.
They are not tangent-space normal textures or calibrated metric depths.

Use previews/normal for camera-normal RGB, normallight for a raking light,
offsetError for crop sensitivity, and scaleError for disagreement with the
full figure. Error colours progress from dark teal to teal, gold and red
at 1, 4 and 12 degrees. The consistent mask only selects interior skin with
z > 0.35 and sensitivity below 4 degrees in the shift and 15 degrees in the
scale test. It can still include systematic errors such as pigment relief.

Overlapping magnified panels exist for the three forward views. The macro
preview averages the four panels in the registered pixel grid. Local colour
features affect their results, so no merged surface is promoted. The camera
positions are intended targets, not solved extrinsics for each photograph.
"""


def package():
    info = bank.read(OBS / "cameras.json")
    rows = {}
    for v in CAMERAS:
        rows[v] = diagnostics(v, info)
        item = rows[v]["results"]
        print(v, item["jitter"], item["bodyHead"], item.get("magnified"), flush=True)
    keys = views(rows)
    urls = [
        link(keys[a], keys[b], "Face", v)
        for a, b, v in [
            ("normallight", "offsetError", "Low L"),
            ("normal", "scaleError", "Rear"),
            ("normallight", "macrolight", "Front"),
            ("normal", "macroError", "L 45"),
        ]
    ]
    evidence = dict(
        records=rows, keys=keys, urls=urls, plan=digest(OBS / "cameras.json")
    )
    (OBS / "evidence.json").write_bytes(bank.encode(evidence))
    path = HOME / "Orla-Krea-normals.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr(ZipInfo("README.txt"), NOTES.encode())

        def file(src, folder=""):
            archive.writestr(ZipInfo(folder + src.name), src.read_bytes())

        for name in ("cameras.json", "evidence.json", "timing.json"):
            file(OBS / name)
        for v in CAMERAS:
            for ext in (".json", ".npz"):
                file(OBS / (v + ext), "fields/")
            for k in rows[v]["previews"]:
                file(HOME / ("sensor" + k + v + ".png"), "previews/" + k + "/")
    with ZipFile(path) as check:
        if check.testzip() is not None:
            raise ValueError("Invalid archive")
    print(path, digest(path))
    return evidence


if __name__ == "__main__":
    package()
