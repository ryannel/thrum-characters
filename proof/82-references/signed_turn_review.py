"""Reopen one Orla turn against its signed design with no provider calls."""

import argparse

import numpy as np
from PIL import Image

import bank
import character_sheet
import designs
import signed_turn
from ledger import price
from measure import distance

OUTPUT = "8033dbf7845463e86205a6d16a76834b5024804a3192c9339d4ba48ce9f9cd91"
OUTFIT_OUTPUT = "21ef8d1e8389ae3834504a23dbc73f8b33006247fb297dfdbb81ff9fa4c0a36a"


def review(outfit=False):
    request, _ = signed_turn.plan(outfit)
    name, role = request["subject"], request["role"]
    if outfit:
        grid, views = (4, 1), character_sheet.VIEWS
        title = "From front photo · 4 views · 4K"
        expected = OUTFIT_OUTPUT
    else:
        grid, views = (5, 2), bank.ORBIT
        title = "Signed design → 10 views · 8K"
        expected = OUTPUT
    folder = bank.BANK / "inputs" / name / role / "first"
    path = folder / "image.png"
    outcome = bank.read(folder / "outcome.json")
    if (
        bank.read(folder / "submission.json") != request
        or outcome["status"] != "received"
        or outcome["outputs"] != 1
        or outcome["sha256"] != expected
        or bank.filehash(path) != expected
    ):
        raise ValueError("Check signed design, capture receipt and output")
    cache = bank.Cache(bank.BANK, False)
    asset, source, a = designs.review_image(cache, name)
    frames = {}
    with Image.open(path) as im:
        if list(im.size) != outcome["size"]:
            raise ValueError("Check capture dimensions")
        if outfit:
            frames = character_sheet.frames(cache, im)
        else:
            for i, angle in enumerate(views):
                crop = bank.cell(im, i, grid)
                tile = im.crop(crop).convert("RGB")
                rgb = np.asarray(tile)
                info, mask, _ = bank.analyse(rgb, angle)
                tile.thumbnail((150, 150))
                frames[angle] = dict(
                    images=dict(
                        colour=bank.image(cache, rgb),
                        mask=bank.image(cache, mask.astype("uint8") * 255),
                    ),
                    thumb=bank.image(cache, np.asarray(tile)),
                    crop=crop,
                    **info,
                )
                print(angle, info["box"], "margin", info["margin"])
    row = dict(
        name=name,
        role=role,
        kind="body",
        size=outcome["size"],
        inputs=dict(
            files=dict(colour=outcome["sha256"]),
            parent=asset["sha256"],
            model=outcome["model"],
            prompt=bank.digest(request["prompt"].encode()),
        ),
        frames=frames,
        views=list(frames),
        stats={},
    )
    b = cache.blob(bank.encode(row), "json").split(".")[0]
    with bank.updating(bank.REVIEW / "catalog.json") as index:
        catalog = index.setdefault(name, {})
        current = catalog.get("signed-design", {})
        if current.get("key", a) != a:
            raise ValueError("Signed design has changed in the viewer")
        catalog["signed-design"] = dict(
            current, title="Signed design", key=a, views=["Front"], kind="body"
        )
        catalog[role] = dict(
            title=title, key=b, views=list(frames), kind="body"
        )
    base = source["frames"]["Front"]["face"]
    face = frames["Front"]["face"]
    if base and face:
        for feature in ("pupil", "mouth"):
            print(feature, base[feature], face[feature])
        print("Mean landmark gap in eye spans", distance(base, face))
    print("Estimated USD", price(outcome["usage"]))
    link = f"http://127.0.0.1:5204/references/?person={name}&a={a}&b={b}"
    print(link + "&region=Face")
    if base and face and not outfit:
        # Match the vertical eye-to-sole span despite hair and framing differences.
        height = source["size"][1]
        _, top, _, h = frames["Front"]["box"]
        ratio = (top + h - face["eyes"][1]) / (asset["sole"] - base["eyes"][1])
        zoom = height * ratio / h
        pan = (asset["sole"] - h / (2 * ratio) - height / 2) / (height * 1.08)
        print(f"{link}&z={zoom:.5f}&y={pan:.5f}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--outfit", action="store_true", help="Four clothed design views")
    review(cli.parse_args().outfit)
