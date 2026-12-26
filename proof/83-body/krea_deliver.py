"""Rebuild the registered front offline. Only the private archive contains imagery."""

import argparse
import json
import cv2
from krea_full import OUT, HOME, TARGET, verify, digest, shot, export, Image, np
from krea_material import outline, process
from h3 import PORTRAIT


def build():
    if digest(TARGET) != PORTRAIT:
        raise ValueError("Restore the original portrait")
    sources = {n: verify(n) for n in ("labframe", "pearl", "eyeglance", "rigfull")}
    rgb, windows = shot([("pearl", 0.48)])
    if len(windows) != 19:
        raise ValueError("Incomplete body coverage")
    row = export("shapeview", rgb, dict(windows=windows, sources=sources))
    OUT.mkdir(exist_ok=True)
    if (OUT / "fields.json").exists():
        if json.loads((OUT / "fields.json").read_bytes())["image"] != row["photo"]:
            raise ValueError("A different surface study already exists")
    (OUT / "image.png").write_bytes((HOME / "shapeview.png").read_bytes())
    (OUT / "image.sha").write_text(row["photo"])
    return rgb


def sample_mask(valid):
    """This camera only. Reject the discontinuities seen in the saved crops."""
    keep = valid.copy()
    # Measured in the complete camera, on both independently sampled hands.
    # The nail and the shadowed interdigital folds need dedicated views.
    for x, y in [
        (284, 3490),
        (300, 3625),
        (430, 3710),
        (650, 3724),
        (938, 3633),
        (4692, 3633),
        (4983, 3718),
        (5202, 3696),
        (5339, 3608),
        (5359, 3503),
    ]:
        cv2.circle(keep, (x, y), 60, 0, -1)
    for x, y in [
        (825, 3450),
        (611, 3486),
        (493, 3458),
        (402, 3448),
        (4823, 3440),
        (5010, 3485),
        (5123, 3450),
        (5220, 3450),
    ]:
        cv2.circle(keep, (x, y), 59, 0, -1)
    for x, y in [(2064, 2110), (3568, 2110), (2725, 4490), (2907, 4490)]:
        cv2.ellipse(keep, (x, y), (116, 171), 0, 0, 360, 0, -1)
    # A thin rim under the jaw, dimples, and folds at both sides of the nose.
    cv2.ellipse(keep, (2824, 1148), (304, 214), 0, 18, 162, 0, 61)
    for x in (2670, 2986):
        cv2.ellipse(keep, (x, 1145), (57, 92), 0, 0, 360, 0, -1)
    for x in (2460, 3180):
        cv2.ellipse(keep, (x, 900), (71, 219), 0, 0, 360, 0, -1)
    keep[7980:] = 0
    _, labels, areas, _ = cv2.connectedComponentsWithStats(keep)
    keep[areas[labels, 4] < 1400] = 0
    return keep


def materials(rgb):
    mask = outline(rgb)
    camera, colour, valid = process(rgb, mask)
    safe = sample_mask(valid)
    for data, name in [(mask, "outline"), (valid, "valid"), (safe, "eligible")]:
        Image.fromarray(data).save(OUT / (name + ".png"))
    recipe = dict(
        original=digest(OUT / "image.png"),
        outline=digest(OUT / "outline.png"),
        valid=digest(OUT / "valid.png"),
    )
    export("flatview", camera, recipe)
    export("skincolour", colour, recipe)
    masked = Image.fromarray(colour)
    masked.putalpha(Image.fromarray(safe))
    masked.save(OUT / "samples.png", compress_level=3)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("all", "image", "material"), default="all")
    args = cli.parse_args()
    if args.stage in ("image", "all"):
        rgb = build()
    else:
        if digest(OUT / "image.png") != (OUT / "image.sha").read_text():
            raise ValueError("Check saved exposure")
        rgb = np.array(Image.open(OUT / "image.png"))
    if args.stage in ("material", "all"):
        materials(rgb)
