"""Verify and package the proposed Orla front. Offline, independent of rented machines."""

from zipfile import ZipFile, ZipInfo
from PIL import Image
import numpy as np

from krea_full import HOME, OUT, digest, bank, verify, TARGET
from krea_review import H3
from krea_surface import validate
from krea_views import build
from krea_ciara import a8_text
from krea_camera import HERE


def compact(row):
    return dict(
        sha256=row["photo"],
        size=row["size"],
        eyePx=row["face"]["pupil"],
        landmarkGap=row.get("distance"),
        neckStops=row["neck"]["stop"],
        pairedLight=row["light"]["pairs"],
    )


def study():
    fields, box = validate()
    keys = build()
    before = bank.read(HOME / "results.json")["records"]
    if (
        digest(TARGET) != before["target"]["photo"]
        or digest(H3) != before["h3"]["photo"]
    ):
        raise ValueError("Check baselines")
    frame = bank.read(HOME / "shapeview.review")
    tiled = frame["recipe"]["windows"]
    stats = {k: compact(before[k]) for k in ("refined", "h3")}
    for k in ("shapeview", "flatview", "skincolour"):
        row = bank.read(HOME / (k + ".review"))
        stats[k] = compact(row)
    samples = {
        name: verify(name)
        for name in [
            *frame["recipe"]["sources"],
            *tiled,
            "labround",
            "labheart",
            "laboval",
            "lablong",
            "labsquare",
            "labdiamond",
            "labsoft",
        ]
    }
    if len(tiled) != 19 or any(
        samples[n]["photo"] != q["photo"] for n, q in tiled.items()
    ):
        raise ValueError("Wrong set of windows")
    a8 = bank.read(HOME / "labsoft.json")
    if (
        a8["positive"]["inputs"]["text"] != a8_text()
        or a8["sampler"]["inputs"]["seed"] != 707
    ):
        raise ValueError("Check Ciara A8")
    valid = np.asarray(Image.open(OUT / "eligible.png"))
    photo = np.asarray(Image.open(OUT / "samples.png").getchannel("A"))
    if not np.array_equal(valid, photo) or np.any(
        (valid > 0) & (np.asarray(Image.open(OUT / "valid.png")) == 0)
    ):
        raise ValueError("Colour sample outside the eligible regions")
    inspection = bank.read(OUT / "inspection.json")
    if (
        inspection["photo"] != fields["image"]
        or inspection["fields"] != fields["sha256"]
    ):
        raise ValueError("Invalid inspection")
    files = [
        "traced.png",
        "outline.png",
        "eligible.png",
        "samples.png",
        "fields.npz",
        "proposal.npz",
        "normal-raw.png",
        "normal-limited.png",
        "relief-raw.png",
        "relief-limited.png",
        "controls.npz",
        "sensitivity.json",
        "inspection.json",
        "viewer.json",
    ]
    return dict(
        target=digest(TARGET),
        frames=stats,
        usedPixels=int((valid > 0).sum()),
        normalBox=box,
        viewer=keys,
        sha256={p: digest(OUT / p) for p in files},
        returns={n: r["graph"] for n, r in samples.items()},
        review=inspection["review"],
    )


NOTES = """Orla • Krea 2 • front trial, 23 December 2026

Open 01-review.png for likeness. 02-geometry-input.png is the exact colour
frame supplied to Sapiens. 03-colour-estimate.png is a lighting-reduced
visualisation. Use only samples.png with its alpha for a colour test.
Black in eligible.png means unknown. Do not copy shade into a base colour.
The images share the same 5632 x 8448 registration. Local refinement and
the portrait have been assembled onto a 1408 x 2112 body exposure.

The original fields.npz is float32 in camera coordinates. See fields.json
for boxes in full-resolution pixels [left, top, right, bottom), size W,H.
The _face observations use 768 x 1024. _soft and _offset are sensitivity
controls. Left and right in limb keys refer to the screen. The predictions
are neither registered tangent-space maps nor calibrated scans.
normal-*.png and relief-*.png are previews. proposal.npz is an optional,
filtered camera normal estimate for the face box. Keep inFrame false pixels
out. Some small surface texture is lost and holes opened by angle rejection
remain in inspection.json. No mesh has been changed or accepted.
"""


def package():
    result = study()
    evidence = bank.encode(result)
    pin = HERE / "krea-front.json"
    if pin.exists() and bank.read(pin) != result:
        raise ValueError("Saved evidence changed")
    (OUT / "evidence.json").write_bytes(evidence)
    path = HOME / "Orla-Krea-front.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr(ZipInfo("README.txt"), NOTES.encode())
        for k, name in [
            ("flatview", "01-review"),
            ("shapeview", "02-geometry-input"),
            ("skincolour", "03-colour-estimate"),
        ]:
            archive.writestr(ZipInfo(name + ".png"), (HOME / (k + ".png")).read_bytes())
        for name in [
            *result["sha256"],
            "fields.json",
            "controls.json",
            "evidence.json",
        ]:
            archive.writestr(ZipInfo(name), (OUT / name).read_bytes())
    with ZipFile(path) as check:
        if check.testzip() is not None:
            raise ValueError("Archive check failed")
    print(path, path.stat().st_size, digest(path))


if __name__ == "__main__":
    package()
