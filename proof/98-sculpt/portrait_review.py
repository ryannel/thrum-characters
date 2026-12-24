"""One renderer and fitted camera per column. Exact crop or stop."""

from PIL import Image
from target import SUBJECT, HOME, read, digest
from studio import save, board
import argparse


def row(labels, tag):
    a = HOME / labels[0]
    images = [Image.open(a / (tag + "-reference.png")).convert("RGB")]
    reference = digest(a / (tag + "-reference.png"))
    for name in labels:
        folder = HOME / name
        record = read(folder / (tag + ".json"))
        if record["source"] != digest(folder / SUBJECT.blend) or record[
            "result"
        ] != digest(folder / (tag + ".png")):
            raise ValueError("Stale photograph")
        if reference != digest(folder / (tag + "-reference.png")):
            raise ValueError("Reference crops differ")
        images.append(Image.open(folder / (tag + ".png")).convert("RGB"))
    return images


def run(labels, titles, tags, name):
    rows = [row(labels, tag) for tag in tags]
    text = titles if titles else labels
    if len(labels) != len(text):
        raise ValueError("One caption per model")
    im = board(
        rows,
        ["E    /    Reference", *text],
        "ORLA     /     E         ·         Calibrated lens      /      Blender Cycles",
    )
    save(im, HOME / "review" / (name + ".jpg"), im.width)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("labels", nargs="+")
    cli.add_argument("--tags", nargs="+", default=["match"])
    cli.add_argument("--name", default="portrait-fit")
    cli.add_argument("--titles", nargs="*")
    run(**vars(cli.parse_args()))
