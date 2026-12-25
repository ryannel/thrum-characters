"""Show light-only response alongside measured and actual smile motion."""

import argparse
from PIL import Image, ImageDraw
from plates import label, BG, MUTED, MINT, INK, AMBER
from meter102 import synthetic
from synthetic102 import key
from correspond import BASE, checksum, valid, write, read
from motion_bands import MODES, SCALES


def run(tag, source="motionbands1"):
    data = BASE / valid(source) / "audit.json"
    d = read(data)
    if list(SCALES) != d["scales"]:
        raise ValueError("Check scales")
    pictures = synthetic()
    out = BASE / valid(tag)
    out.mkdir()
    img = Image.new("RGB", (1072, 802), BG)
    g = ImageDraw.Draw(img)
    label(g, (20, 15), "Which changes come from motion?", 28, INK, True)
    label(
        g,
        (21, 60),
        "Same rig and camera. Only the light moves between the last two renders.",
        20,
        MUTED,
    )
    for i, (mode, name) in enumerate(
        zip(MODES, ("Rest", "Smile", "Same smile, light reversed"))
    ):
        meta = pictures[key(mode, "front")]
        path = BASE / "sensor1" / key(mode, "front") / "image.png"
        if meta["sha"] != checksum(path):
            raise ValueError("Image changed")
        with Image.open(path) as im:
            face = (
                im.convert("RGB")
                .crop((356, 437, 1692, 1525))
                .resize((334, 272), Image.Resampling.LANCZOS)
            )
        img.paste(face, (20 + 348 * i, 101))
        label(g, (20 + 348 * i, 383), name, 19, INK, True)
    for x, s, c in [
        (20, "Region", MUTED),
        (252, "Rig motion", INK),
        (520, "Estimated motion", MINT),
        (802, "Light change alone", AMBER),
    ]:
        label(g, (x, 442), s, 19, c, True)
    group = d["views"]["front"]["rows"]["total"]
    for i, (k, name) in enumerate(
        [
            ("forehead", "Forehead"),
            ("lid", "Eyelids"),
            ("outer_eye", "Outer eye"),
            ("lower_lid", "Lower eyelid"),
            ("malar", "Upper cheek"),
            ("lip", "Lips"),
        ]
    ):
        y = 486 + 41 * i
        row = group[k]
        label(g, (20, y), name, 19)
        for x, m, c in [
            (252, "true", INK),
            (520, "estimated", MINT),
            (802, "light", AMBER),
        ]:
            v = row[m]
            w = 7 * v
            g.rounded_rectangle((x, y + 5, x + w, y + 19), radius=2, fill=c)
            label(g, (x + w + 10, y), f"{v:.1f}°", 18, c, True)
    label(
        g,
        (20, 747),
        "Root mean square change in surface direction, in small-angle units, at the same skin vertices.",
        17,
        MUTED,
    )
    label(
        g,
        (20, 773),
        "The last column would be zero if the estimator were independent of lighting.",
        17,
        MUTED,
    )
    img.save(out / "light.png")
    write(
        out / "receipt.json",
        dict(source=checksum(data), image=checksum(out / "light.png")),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="motionbands1")
    run(**vars(cli.parse_args()))
