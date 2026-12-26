"""Conservative camera-normal exports for the original ten photographed windows.

Use the visible tests and masks for inspection. Never write into a sculpt,
material or the measured arrays. The RGB photographs do not enter the normals.
"""

from zipfile import ZipFile, ZipInfo
import cv2
import numpy as np
from PIL import Image

from krea_multi import HOME, OBS, CAMERAS, validate, digest, bank
from krea_quality import (
    compare,
    field_in_window,
    mask_areas,
    stats,
    angle,
    bend,
    compare_spots,
    unit,
    shade,
    save_image,
)
from krea_surface import patches, suppress
from krea_palette import features
from krea_review import publish
from krea_repeat import VIEWS10
from krea_trial import link

FOLDER = OBS / "head-directions"


def encode16(n, valid):
    if (
        n.shape != valid.shape + (3,)
        or valid.dtype != np.bool_
        or not np.isfinite(n).all()
        or not valid.any()
    ):
        raise ValueError("Check normal grid and mask")
    if np.max(np.abs(np.linalg.norm(n[valid], axis=1) - 1)) > 1e-4:
        raise ValueError("Non-unit direction")
    rgb = np.uint16(np.rint(np.clip((n.astype(np.float64) + 1) * 32767.5, 0, 65535)))
    rgb[~valid] = 0
    return np.dstack((rgb, valid.astype(np.uint16) * 65535))


def export16(path, n, valid):
    rgba = encode16(n, valid)
    if not cv2.imwrite(str(path), rgba[:, :, [2, 1, 0, 3]]):
        raise ValueError("Normal export failed")
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw.dtype != np.uint16 or not np.array_equal(raw[:, :, [2, 1, 0, 3]], rgba):
        raise ValueError("Check normal precision or order")
    decoded = rgba[valid, :3].astype(float) / 32767.5 - 1
    error = np.max(np.abs(decoded - n[valid]))
    if error > 1.55e-5:
        raise ValueError("Quantisation exceeded a half-step")
    return dict(sha=digest(path), maxComponentError=float(error))


def shield(v, row, im, base):
    head = row["regions"]["head"]
    if v == "front":
        zones, _ = patches(head["box"], im)
        protect = zones["eyes"] | zones["mouth"] | zones["nose"]
    else:
        bound = {"box": row["head"], "size": [1280, 1600]}
        gate, ok = field_in_window(features(v).astype("f"), bound, head)
        protect = (gate > 2) | ~ok
    # Leave corners and sharply changing anatomy alone, including ear folds.
    broad = unit(cv2.GaussianBlur(base, (0, 0), 6.0))
    dev = angle(base, broad) > 12
    protect = cv2.dilate(np.uint8(protect | dev), np.ones((11, 11), "uint8")) > 0
    return protect


def propose(v, row, im, samples):
    counts, tests = compare(v, row, im, samples)
    head = row["regions"]["head"]
    base = tests["normal"]
    covered = tests["consistent"]
    selected = shield(v, row, im, base)
    shape, skin, centres = mask_areas(im, v, head)
    valid = shape & (np.linalg.norm(base, axis=2) > 0.99)
    active = skin & (base[:, :, 2] > 0.35)
    result, weight = suppress(base, active, selected)
    if not np.array_equal(result[selected | ~active], base[selected | ~active]):
        raise ValueError("Protected measurement changed")
    if not valid.any() or not covered.any() or np.any(covered & ~valid):
        raise ValueError("Check visibility")
    changed = weight > 0
    delta = angle(result, base)
    delta[~changed] = 0
    use = covered & ~selected
    # Signal tests retain the same colour-selected peaks for both predictions.
    # Include only fully treated centres, and record how many were excluded.
    chosen = centres & (weight > 0.999)

    def score(n):
        return compare_spots(bend(n), chosen) if chosen.any() else None

    data = dict(
        subject=int(valid.sum()),
        stable=int(covered.sum()),
        eligible=int(use.sum()),
        filtered=int(changed.sum()),
        protected=int(selected.sum()),
        protectedChanged=int(np.any(result != base, axis=2)[selected].sum()),
        angleAll=stats(delta[valid]),
        angleFiltered=stats(delta[changed]),
        peaks=int(centres.sum()),
        testedPeaks=int(chosen.sum()),
        initial=score(base),
        limited=score(result),
        diagnostic=counts,
    )
    return data, base, result, valid, use, weight


def write(v, spec):
    receipt = validate(v, spec, OBS)
    row = spec["images"][v]
    path = HOME / (row["name"] + ".png")
    if digest(path) != row["sha256"]:
        raise ValueError("Shape photograph changed")
    with Image.open(path) as pic, np.load(OBS / (v + ".npz")) as samples:
        data, original, filtered, subject, use, weight = propose(v, row, pic, samples)
    data["maps"] = {}
    for folder, n, valid in (
        ("observed", original, subject),
        ("limited", filtered, subject),
        ("interior", filtered, use),
    ):
        (FOLDER / folder).mkdir(exist_ok=True, parents=True)
        data["maps"][folder] = export16(FOLDER / folder / (v + ".png"), n, valid)
    data["receipt"] = receipt
    data["previews"] = {}
    light = (0.93, 0.36, 0.19)
    for k, img in dict(
        raw=shade(original, subject, light),
        limited=shade(filtered, subject, light),
        retained=use.astype("uint8") * 255,
        weight=np.uint8(np.rint(weight * 255)),
    ).items():
        name = "field" + k + v
        info = save_image(name, img)
        data["previews"][k] = dict(name=name, **info)
    print(v, data["eligible"], data["testedPeaks"], data["angleFiltered"], flush=True)
    return data


NOTES = """Camera-space head directions · technical trials for Orla

Each PNG is linear RGBA, 16 bits per component. Disable sRGB conversion,
colour management and premultiplication. Read only pixels with alpha 65535.
Decode xyz as 2 * rgb / 65535 - 1 and normalise. The axes point to the
right of the image, up and towards the camera. This is a camera-space
prediction. It cannot be used directly as a UV tangent-space normal map.

observed   Original unit predictions inside the estimated silhouette.
limited    A gentle spatial low-pass on broad skin, protecting eyes, lips,
           nose, sharp forms and silhouettes. It may also remove true relief.
interior   Same candidate restricted to the stable interior skin selection.
weight     Filter strength, greyscale 8 bit. Black means unchanged.

Every image is native 768 x 1024. The half-open crop rectangles under
images / [camera] / regions / head / box in cameras.json refer to the
5632 x 8448 shape exposures, independent of the later fitted portraits.
Raw floats, offset tests, point maps and coverage are archived in the
separate Orla-Krea-normals.zip. The numeric checks in evidence.json compare
the same skin features before and after the filter. An improvement does
not certify an accurate surface. Never infer texture relief from pigments.
"""


def package():
    spec = bank.read(OBS / "cameras.json")
    rows = {v: write(v, spec) for v in CAMERAS}
    keys = {}
    for layer in ("raw", "limited", "retained", "weight"):
        all_rows = {
            rows[v]["previews"][layer]["name"]: rows[v]["previews"][layer]
            for v in CAMERAS
        }
        views = dict(zip(VIEWS10, all_rows))
        keys[layer] = publish("relief " + layer, views, all_rows)
    urls = [
        link(keys["raw"], keys["limited"], "Fit", angle)
        for angle in ("Front", "L 45", "Low R")
    ]
    urls.append(link(keys["retained"], keys["weight"], "Fit", "R 45"))
    data = dict(plan=digest(OBS / "cameras.json"), rows=rows, keys=keys, urls=urls)
    content = bank.encode(data)
    (FOLDER / "evidence.json").write_bytes(content)
    archive = HOME / "Orla-Krea-directions16.zip"
    with ZipFile(archive, "w") as z:

        def add(n, b):
            z.writestr(ZipInfo(n), b)

        add("README.txt", NOTES.encode())
        add("cameras.json", (OBS / "cameras.json").read_bytes())
        add("evidence.json", content)
        for v, r in rows.items():
            for f in r["maps"]:
                p = FOLDER / f / (v + ".png")
                if digest(p) != r["maps"][f]["sha"]:
                    raise ValueError(v)
                add(f + "/" + v + ".png", p.read_bytes())
            add(
                "weight/" + v + ".png",
                (HOME / ("fieldweight" + v + ".png")).read_bytes(),
            )
    with ZipFile(archive) as check:
        if len(check.namelist()) != 43 or check.testzip() is not None:
            raise ValueError("Corrupt export")
    print(archive, digest(archive))
    return data


if __name__ == "__main__":
    package()
