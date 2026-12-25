"""An original camera crop, an eye measurement and a separate smile prediction."""

import argparse
from PIL import Image, ImageDraw
from plates import label, INK, BG, MINT, MUTED
from neutral104 import read, OUT, IMAGES, valid, checksum


def run(tag, source, angle, index=0):
    root = OUT / valid(source)
    base = OUT / valid(angle)
    meta = read(base / "receipt.json")
    results = read(root / "prediction.json")["results"]
    if (
        checksum(root / "prediction.json") != meta["source"]
        or any(
            checksum(base / (name + ".jpg")) != sha
            for name, sha in meta["files"].items()
        )
        or meta["views"][index] not in ("left", "right")
        or meta["names"][0] != "recorded"
        or len(meta["names"]) != 3
    ):
        raise ValueError("Check comparison sources")
    ids = Image.open(base / "lips.jpg")

    side = meta["views"][index]
    out = OUT / valid(tag)
    out.mkdir()
    key = "neutral_" + side + ("_L" if side == "left" else "_R")
    names = meta["names"]
    from predict104 import package, read_eyes, eye
    from neutral104 import load

    report = read(root / "prediction.json")
    session = load("photo", report["inputs"]["width"])
    if session.meta != report["inputs"]:
        raise ValueError("Check rig")
    skull = read(IMAGES / "skullcheck3" / "pairs.json")
    target = next(
        t for t in read_eyes(session, skull) if t[0] == "neutral" and t[1] == side
    )
    _, _, sign, pl, crop, center = target
    book = read(IMAGES / "eyesfix1/eye.json")
    pupil = book["observations"]["neutral"][key[8:]]
    canvas = Image.new("RGB", (1108, 560), BG)
    g = ImageDraw.Draw(canvas)
    label(g, (12, 11), "Neutral eye fit     /     Smile prediction", 22, INK, True)
    label(g, (865, 15), "Nessa    ·    " + side + " profile", 17, MUTED)
    for i, (name, heading) in enumerate(
        [(None, "Reference"), (names[0], "Previous"), (names[2], "Joint fit")]
    ):
        x = 11 + i * 364
        label(g, (x, 49), heading, 18, MINT if not i else INK, True)
        y = 46 + index * 300
        a = 8 + [0, 1, 3][i] * 402
        if name:
            state = package(name, session)
            tile, measure = eye(session.mesh, state, "neutral", side, sign, pl, center)
            if measure != results[name]["eyes"][key]:
                raise ValueError("Eye verification")
        else:
            tile = crop
        canvas.paste(tile.resize((356, 201), Image.Resampling.LANCZOS), (x, 76))
        canvas.paste(
            ids.crop((a, y, a + 396, y + 264)).resize(
                (356, 237), Image.Resampling.LANCZOS
            ),
            (x, 307),
        )
        if i:
            obs = results[name]["eyes"][key]
            text = f"Pupil area    {obs['pupil_mm2']:.2f} mm²"
        else:
            text = f"Dark region    {pupil['area']:.2f} mm²"
        label(g, (x, 280), text, 16, MUTED)
    canvas.save(out / "check.jpg", quality=97, subsampling=0)
    print(tag)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("source")
    cli.add_argument("angle")
    cli.add_argument("--index", type=int, default=0)
    run(**vars(cli.parse_args()))
