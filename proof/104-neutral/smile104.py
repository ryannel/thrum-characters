"""Blinded-to-smile camera trials on the same active mesh and original crops."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from neutral104 import (
    read,
    OUT,
    IMAGES,
    valid,
    checksum,
    write,
    load,
    ORDER,
    Plane,
    draw,
)
from predict104 import package
from depth_inputs import read_split
from inspection.crown_address import crown_ids
from harness.stage import invert, apply
from plates import label, clay, MINT, INK, BG, MUTED
from projection_trace import marked
from pupil_check import plate


class Crop:
    def __init__(self, obs):
        self.map = invert(obs.affine)
        self.size = obs.mask.shape[::-1]

    def clip(self, q):
        return np.c_[apply(self.map, q[:, :2]), q[:, 2]]


def panel(names, size, rows):
    w, h = size
    grid = Image.new("RGB", (len(names) * (w + 6) + 10, len(rows) * (h + 36) + 58), BG)
    g = ImageDraw.Draw(grid)
    for i, c in enumerate(names):
        label(g, (8 + i * (w + 6), 11), c, 22, INK, True)
    for j, row in enumerate(rows):
        for i, (piece, caption) in enumerate(row):
            x, y = 8 + i * (w + 6), 46 + j * (h + 36)
            grid.paste(piece.resize((w, h), Image.Resampling.LANCZOS), (x, y))
            label(g, (x + 3, y + h + 3), caption, 16, MINT if i == 0 else MUTED)
    return grid


def run(
    tag,
    source,
    names,
    titles=None,
    views=("left", "front", "right", "low", "right45"),
    light=-40,
):
    start = monotonic()
    out = OUT / valid(tag)
    doc = read(OUT / valid(source) / "prediction.json")
    out.mkdir()
    session = load("photo", doc["inputs"]["width"])
    mesh = session.mesh
    if doc["inputs"] != session.meta:
        raise ValueError("Check geometry and bearing")
    hold, pts, rgb, proof = read_split()
    if proof != doc["targets"]:
        raise ValueError("Check targets")
    states = {name: package(name, session) for name in names}
    for name, row in states.items():
        if row.path != doc["results"][name]["source"]:
            raise ValueError("Check alignment record")
    labels = crown_ids(mesh)
    labels = np.where(mesh.part == 5, labels, 0)
    collection = []
    signs = []
    faces = []
    skull = read(IMAGES / "skullcheck3" / "pairs.json")
    for k in views:
        target = hold[k]
        image = Image.fromarray(rgb[k])
        if image.size != (600, 400):
            raise ValueError("Check registration scale")
        pitch = session.plates[k].plane.pitch
        # The crop is fixed for all lenses and both shapes.
        origin = session.starts["recorded"][k].project(
            session.anchor + np.array([0.0, 50.0, -44.0])
        )[:2]
        pl = Plane(origin, pitch, (660, 780), 0.25)
        pic, warp, sha = plate(skull, k, "smile")
        if proof[k]["image"] != sha:
            raise ValueError("Check smiling photograph")
        view = Image.fromarray(pl.photo(pic, warp))
        cuts = [(view, k)]
        ix = np.unique(target.ids)
        marks = marked(image, {i: target.ids == i for i in ix if i}, True)
        y, x = np.where(target.mask)
        if not len(y):
            raise ValueError("Insufficient enamel")
        u, z = np.clip(
            [np.median(x), np.median(y)], [198.0, 132.0], [402.0, 268.0]
        ).astype(int)
        box = (u - 198, z - 132, u + 198, z + 132)
        big = tuple(2 * b for b in box)
        row = [(image.crop(box), k + "    /    upper enamel")]
        hint = [(marks.crop(big), k + "    /    provisional IDs")]
        for name, state in states.items():
            lens = state.cameras[k]
            q = draw(lens, Crop(target), state.action, mesh.tri, mesh.part)
            hit = np.where(q.hit >= 0, labels[q.hit], 0)
            obs = doc["results"][name]["mouth"][k]["visible"]
            area = float(np.mean(hit[target.mask] != 0))
            if abs(area - obs["enamel"]) > 0.002:
                raise ValueError("Depth and render disagree")
            tile = clay(q, 0.16, light=-light if k == "left" else light)
            marks = marked(tile, {i: hit == i for i in np.unique(hit) if i}, False)
            row.append((tile.crop(box), f"Visible overlap   {100*obs['enamel']:.1f}%"))
            hint.append((marks.crop(big), f"ID agreement   {100*obs['same']:.1f}%"))
            rr = draw(lens, pl, state.action, mesh.tri, mesh.part)
            cuts.append((clay(rr, pl.step, light=-light if k == "left" else light), k))
        collection.append(row)
        signs.append(hint)
        faces.append(cuts)
    if titles and len(titles) != len(states):
        raise ValueError("Check number of headings")
    headers = ["Reference", *[n.replace("_", " ") for n in (titles or names)]]
    for name, rows, size in (
        ("lips", collection, (396, 264)),
        ("ids", signs, (450, 300)),
        ("heads", faces, (370, 437)),
    ):
        panel(headers, size, rows).save(
            out / (name + ".jpg"), quality=97, subsampling=0
        )
    write(
        out / "receipt.json",
        dict(
            files={k: checksum(out / (k + ".jpg")) for k in ("lips", "ids", "heads")},
            source=checksum(OUT / source / "prediction.json"),
            names=names,
            headers=headers,
            views=views,
            light=light,
            seconds=round(monotonic() - start, 2),
        ),
    )
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("source")
    cli.add_argument("names", nargs="+")
    cli.add_argument("--titles", nargs="+")
    cli.add_argument(
        "--views",
        nargs="+",
        choices=ORDER,
        default=["left", "front", "right", "low", "right45"],
    )
    cli.add_argument("--light", type=float, default=-40.0)
    run(**vars(cli.parse_args()))
