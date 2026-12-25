"""Show what gets past the tissue at a wide angle, with a common crop."""

import argparse
from time import monotonic
from PIL import Image, ImageDraw
import numpy as np
from scipy.spatial.transform import Rotation
from data107 import valid, write, read, digest, OUT
from registered import performance
from harness.stage import Lens
from inspection.plane import Plane
from inspection.projection import draw
from inspection.seal_visibility import measure
from plates import label, clay, BG, INK, AMBER, MINT, MUTED


def run(
    tag,
    studies=("wide2", "wide1", "wide3"),
    masters=("occlude3", "occlude4", "occlude5"),
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    cell = 346
    pic = Image.new("RGB", (cell * len(masters) + 20, 590), BG)
    ink = ImageDraw.Draw(pic)
    label(ink, (15, 10), "Lip closure    /    Rest from below", 25, INK, True)
    label(
        ink,
        (15, 47),
        "The same cutout at 27.2° yaw and −57° pitch. Red marks gum visible through the lips.",
        18,
        MUTED,
    )
    common = None
    box = None
    result = {}
    for i, (tag0, master) in enumerate(zip(studies, masters, strict=True)):
        file = OUT / valid(tag0) / "audit.json"
        e = read(file)
        rec = e["results"][master]
        pose = next(performance(master, ["blink"], 2))[1]
        if pose.sha != rec["asset"]:
            raise ValueError("Check file")
        open_views = sum(len(v) for v in rec["scores"].values())
        total = len(e["yaw"]) * len(e["pitch"]) * len(rec["scores"])
        frame = {k: e[k] for k in ["pitch", "yaw", "site", "step", "center"]}
        if common and common != frame:
            raise ValueError("Different cameras")
        common = frame
        R = Rotation.from_euler("YX", [27.2, 57.0], degrees=True).as_matrix().T
        size = (1760, 860)
        step = e["step"]
        camera = Lens(
            np.array(size),
            R,
            np.array(e["site"]),
            1.0 / step,
            np.array(e["center"]),
            0.0,
        )
        image = draw(
            camera,
            Plane((np.array(size) - 1.0) * 0.5, step, size, step),
            pose.neutral,
            pose.tri,
            pose.part,
        )
        record = measure(image.part, step)["areas"]
        area = record["oral"]["area"]
        expected = sum(
            v["areas"]["oral"]["area"]
            for v in rec["scores"]["2/rest"]
            if abs(v["yaw"] - 27.2) < 0.01 and v["pitch"] == -57.0
        )
        if area != expected or area != record["gum"]["area"]:
            raise ValueError(f"First hits changed {area} {expected}")
        if box is None:
            y, x = np.nonzero(image.part == 8)
            box = (int(np.mean(x)), int(np.mean(y)))
        x0, y0 = box
        X = i * cell + 14
        names = ["Arch response", "Sagittal sections", "Oblique sections"]
        label(ink, (X, 84), names[i], 20, INK, True)
        plate = clay(image, step, light=43)
        photo = plate.crop((200, 95, 1560, 855)).resize(
            (338, 189), Image.Resampling.LANCZOS
        )
        pic.paste(photo, (X, 116))
        ink.rectangle(
            (
                X + (x0 - 200 - 76) // 4,
                116 + (y0 - 95 - 37) // 4,
                X + (x0 - 200 + 76) // 4,
                116 + (y0 - 95 + 37) // 4,
            ),
            outline=AMBER,
            width=2,
        )
        pixels = np.asarray(plate).copy()
        pixels[image.part == 8] = [255, 65, 58]
        cut = Image.fromarray(pixels).crop((x0 - 76, y0 - 37, x0 + 76, y0 + 37))
        pic.paste(cut.resize((338, 165), Image.Resampling.NEAREST), (X, 311))
        label(
            ink,
            (X, 486),
            f"{area:.4f} mm² exposed in this view",
            17,
            AMBER if area else MINT,
        )
        label(
            ink,
            (X, 517),
            f"{open_views} / {total} views show the interior",
            18,
            INK,
            True,
        )
        result[master] = dict(
            asset=pose.sha,
            input=digest(file),
            area=area,
            failed=open_views,
            total=total,
        )
    label(
        ink,
        (15, 555),
        "Bottom row spans 7.6 mm. Counts cover four closed poses and two smooth mesh resolutions.",
        16,
        MUTED,
    )
    pic.save(out / "oblique.png")
    write(
        out / "photo.json",
        dict(studies=studies, results=result, seconds=round(monotonic() - tick, 2)),
    )
    print(result, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--studies", nargs=3, default=["wide2", "wide1", "wide3"])
    cli.add_argument("--masters", nargs=3, default=["occlude3", "occlude4", "occlude5"])
    run(**vars(cli.parse_args()))
