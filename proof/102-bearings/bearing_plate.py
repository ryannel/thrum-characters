"""Show what coverage and residuals miss on an exact rig."""

from bearing_check import NET, NAMES, inputs
from ray_tracks import area, anchors, reference
from correspond import REF, BASE, checksum, read, valid
from paths102 import Photos
from ray_plot import label, ring, BG, MINT, AMBER, MUTED, INK
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
import argparse
import numpy as np


def render(folder):
    root = BASE / valid(folder)
    data = read(root / "prediction.json")
    if data["inputs"]["registration"] != checksum(REF) or data["inputs"][
        "network"
    ] != checksum(NET):
        raise ValueError("Check replay")
    source = "calm2"
    cases = data["cases"][source]
    actor = Photos("field1", source, True)
    repeated = Photos("flip1", source, True)
    upper = {}
    all_head = {}
    eyes = {}
    for k in NAMES:
        mask, t = anchors(reference(k) if k != "left45" else "cleft45")
        upper[k] = mask.astype("B")
        all_head[k] = area(k, omit_mouth=True)
        eyes[k] = t
    img = Image.new("RGB", (1225, 684), BG)
    b = ImageDraw.Draw(img)
    label(
        b,
        (20, 12),
        "Calibrating a known rigid head    /    Can we trust the camera at the mouth?",
        26,
        INK,
        True,
    )
    label(
        b,
        (20, 56),
        "Green dots show training matches to the left profile. Orange marks the query near the mouth.",
        18,
        MUTED,
    )
    for i, (name, header, r, check) in enumerate(
        [
            ("upper", "Upper head", upper, None),
            ("head", "Cheeks and chin included", all_head, None),
            ("head_twice", "Stricter mirror agreement", all_head, repeated),
        ]
    ):
        bank, _, counts = inputs(actor, r, check)
        row = cases["tests"][name]
        if counts != row["counts"]:
            raise ValueError("Check matched locations")
        p, _ = bank["front", "left"]
        crop = np.array([286, 50])
        f = 390 / 1460
        with Image.open(actor.sources["front"]) as src:
            tile = src.crop((143, 25, 873, 815)).resize(
                (390, 422), Image.Resampling.LANCZOS
            )
        pen = ImageDraw.Draw(tile)
        xy = (p - crop) * f
        hull = xy[ConvexHull(xy).vertices]
        pen.line([tuple(x) for x in [*hull, hull[0]]], fill=MINT, width=1)
        for t in xy:
            ring(pen, t, MINT, 3)
        ring(pen, (eyes["front"] - crop) * f, AMBER, 7)
        left = 20 + 397 * i
        label(b, (left, 96), header, 21, INK, True)
        img.paste(tile, (left, 130))
        tests = row["trials"]["recorded"]["after"]
        value = row["coverage"]["front_left"][0]
        label(
            b,
            (left, 565),
            f"{len(p)} pairs   /   {value['edge']:.0f} px beyond support",
            18,
            INK,
            True,
        )
        label(
            b,
            (left, 599),
            "Held head, median     %.2f px" % tests["held"]["pooled"][0],
            18,
            MINT,
        )
        label(
            b,
            (left, 630),
            "Known dental points, p90     %.2f px" % tests["material"]["pooled"][1],
            18,
            AMBER,
            True,
        )
    if cases["base"] != actor.fingerprints or cases["mirror"] != repeated.fingerprints:
        raise ValueError("Changed inputs")
    label(
        b,
        (20, 664),
        "Errors pool all camera pairs. A pair with fewer than 12 training matches is excluded from fitting.",
        14,
        MUTED,
    )
    with (root / "coverage.jpg").open("xb") as f:
        img.save(f, "JPEG", quality=97, subsampling=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder")
    render(**vars(cli.parse_args()))
