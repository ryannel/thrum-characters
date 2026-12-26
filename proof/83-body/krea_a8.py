"""Audit the A8 seed, matched reference trials and per-pixel detail without a GPU."""

from zipfile import ZipFile, ZipInfo
import cv2
import numpy as np
from PIL import Image
from krea_review import HOME, TARGET, report, bank, URL, digest
from krea_compare import measure
from krea_portrait import a8_text, read
from h3 import PORTRAIT

SHOTS = (
    "labsoft",
    "labshort",
    "a8text",
    "a8soft",
    "a8firm",
    "a8gentle",
    "a8clear",
    "auburnhi",
)


def contrast(path):
    # The donor shots share a camera. Measure native texture at a common
    # scale on the forehead and cheek. Grain can increase this measure.
    a = Image.open(path).convert("RGB")
    if a.size not in ((1024, 1280), (1536, 1920)):
        raise ValueError(path)
    gray = cv2.cvtColor(
        np.array(a.resize((1024, 1280), Image.Resampling.LANCZOS)), cv2.COLOR_RGB2GRAY
    ).astype("f")
    hi = gray - cv2.GaussianBlur(gray, (0, 0), 2.7)
    return [
        round(float(hi[y:b, x:e].std()), 3)
        for x, y, e, b in [
            (421, 333, 563, 398),
            (332, 586, 420, 689),
            (591, 622, 658, 692),
            (851, 53, 985, 155),
        ]
    ]


def review():
    if digest(TARGET) != PORTRAIT:
        raise ValueError(TARGET)
    d = HOME / "history"
    proof = bank.read(d / "provenance.json")
    if proof["target"] != PORTRAIT or proof["hits"] != [
        "characters/ciara/dataset/v6/ciara_A8_H_front_soft.png"
    ]:
        raise ValueError("Check geometric provenance")
    stats = measure(SHOTS)
    numbers = dict(target=contrast(TARGET))
    for k in SHOTS:
        q = read(k)
        if "adapter" in q or any("lora" in v["class_type"].lower() for v in q.values()):
            raise ValueError("Adapters are not allowed in A8 comparison")
        s = q["sampler"]["inputs"]
        if s["seed"] != 707 or stats[k]["samplerCached"]:
            raise ValueError(k)
        if (
            k not in ("a8gentle", "a8clear")
            and q["positive"]["inputs"]["text"] != a8_text()
        ):
            raise ValueError("Check prompt " + k)
        if "init" in q:
            if stats[k]["inputs"] != {"target.png": PORTRAIT}:
                raise ValueError(k)
            numbers[k] = contrast(HOME / (k + ".png"))
    target = bank.read(HOME / "results.json")["keys"]["target"]
    viewer = [URL + target + "&b=" + stats[n]["key"] + "&region=Face" for n in SHOTS]
    data = dict(
        measures=stats,
        reference=report(TARGET, True),
        texture=numbers,
        urls=viewer,
        provenance=digest(d / "provenance.json"),
    )
    (d / "a8-tests.json").write_bytes(bank.encode(data))
    (d / "A8.txt").write_text(a8_text() + "\n")
    print(numbers)
    return data


NOTES = """Ciara A8 and vanilla Krea 2 Turbo · individual portrait comparisons

The supplied PNG is the anchor. The winding of the hair, earrings and one-sided
lighting belong to the concept portrait. These frames are not texture maps.
A8.txt is the original positive prompt. The v6 source recipe specifies a
different checkpoint and zero character adapter strength. No custom character
weights or original non-stock diffusion checkpoint were used in the replays.

labsoft    original text and seed 707, stock Turbo, 12 steps, 1024 x 1280
labshort   change steps to 8
a8text     original text on stock Turbo at 1536 x 1920
a8soft     same as a8text, starting from the supplied image at 0.25 denoise
a8firm     same, at 0.46
a8gentle   alternate wording, 6 steps and 0.155 denoise
a8clear    same alternate wording at 0.23
auburnhi   2048 x 2560 native from text, FP8 text encoder instead of BF16

The PNG and graph basenames correspond. Replaying a graph on a service can
incur charges. The graphs do not need to be run for review. The evidence JSON
contains hashes and links for the existing local viewer. The likeness numbers
measure geometric agreement. They do not prove which file made the upload.
"""


def package():
    info = review()
    path = HOME / "Ciara-A8-Turbo.zip"
    d = HOME / "history"
    with ZipFile(path, "w") as archive:
        archive.writestr(ZipInfo("README.txt"), NOTES.encode())
        for file in [
            TARGET,
            d / "A8.txt",
            d / "provenance.json",
            d / "a8-tests.json",
            *[HOME / (k + "." + ext) for k in SHOTS for ext in ("json", "png")],
        ]:
            archive.writestr(ZipInfo(file.name), file.read_bytes())
    with ZipFile(path) as check:
        if check.testzip() is not None:
            raise ValueError(path)
    print(path, digest(path))
    return info


if __name__ == "__main__":
    package()
