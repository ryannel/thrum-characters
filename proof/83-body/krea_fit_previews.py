"""Recreate the fitting review panels from the verified local PNGs only."""

from PIL import Image, ImageDraw, ImageFont, ImageOps

from krea_fit import ROOT, FACE, read, digest
from krea_fit_model import diagnostic_names


DEST = ROOT.parent / "follow"
BG = "#181B1D"


def font(size):
    for name in ("/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def original(name):
    p = (FACE if name == "plain" else ROOT) / (name + ".png")
    if digest(p) != read(p.with_suffix(".metrics"))["photo"]:
        raise ValueError("Check original " + name)
    with Image.open(p) as image:
        return image.convert("RGB")


def save(image, name):
    """Do not overwrite existing panels. Check the existing rendered pixels instead."""
    path = DEST / (name + ".png")
    if path.exists():
        with Image.open(path) as old:
            if (
                old.size != image.size
                or old.convert("RGB").tobytes() != image.tobytes()
            ):
                raise ValueError("Review layout or font changed " + name)
    else:
        image.save(path)
    print("Verified", name)


def tiles(name, items, size, *, crop=None, cols=None):
    w, h = size
    c = cols or len(items)
    bottom = 34 if crop else 42
    canvas = Image.new(
        "RGB", (c * (w + 4) - 4, ((len(items) + c - 1) // c) * (h + bottom)), BG
    )
    pen = ImageDraw.Draw(canvas)
    label = font(16 if crop else 17)
    for i, (src, title) in enumerate(items):
        pic = original(src)
        if crop:
            left, top = crop
            panel = pic.crop((left, top, left + w, top + h))
        else:
            panel = ImageOps.contain(pic, size, method=Image.Resampling.LANCZOS)
        x, y = (i % c) * (w + 4), (i // c) * (h + bottom)
        canvas.paste(panel, (x + (w - panel.width) // 2, y + (h - panel.height) // 2))
        pen.text(
            (x + (10 if crop else 12), y + h + (7 if crop else 10)),
            title,
            font=label,
            fill="#EFF5F4",
        )
    save(canvas, name)


def main():
    DEST.mkdir(exist_ok=True)
    choice = Image.new("RGB", (2050, 814), BG)
    pen = ImageDraw.Draw(choice)
    for i, (n, title) in enumerate(
        [
            ("i1", "I1    /    Smaller regions"),
            ("u3", "U3    /    Recommended"),
            ("i2", "I2    /    Fuller"),
        ]
    ):
        img = original(n)
        if img.size != (1344, 768):
            raise ValueError("Check sheet")
        choice.paste(img.crop((0, 0, 680, 768)), (i * 685, 0))
        pen.text(
            (i * 685 + 17, 779),
            title,
            font=font(21),
            fill="#EFF5F4" if i != 1 else "#adead5",
        )
    save(choice, "fit-choice-natural")
    tiles(
        "fit-portrait-and-design",
        [
            ("plain", "A1 · selected face"),
            ("a45", "A45 · relaxed"),
            ("dta0rightquarter", "A0 · controlled"),
        ],
        (323, 523),
    )
    tiles(
        "fit-words-raw",
        [
            ("a0", "No shape phrase"),
            ("a1b", "Seat only"),
            ("a2b", "Bust only"),
            ("a3b", "Both"),
        ],
        (243, 425),
    )
    for part, view, key, box in (
        ("seat", "right", "round", (232, 218, 298, 464)),
        ("bust", "rightquarter", "more", (233, 200, 298, 399)),
        ("waist", "front", "draw", (226, 217, 314, 409)),
    ):
        tiles(
            "fit-words-" + part,
            [
                ("dta0" + view, "Middle guide"),
                ("dtword" + part + view, "Only the phrase"),
                ("dt" + key + view, "Only the guide"),
            ],
            box[2:],
            crop=box[:2],
        )
    for part, keys, views, box in (
        (
            "chest",
            (("less", "Less"), ("a0", "Middle"), ("more", "More")),
            ("rightquarter", "right"),
            (238, 218, 292, 370),
        ),
        (
            "waist",
            (("relax", "Relaxed"), ("a0", "Middle"), ("draw", "Tapered")),
            ("rightquarter", "front"),
            (227, 256, 316, 370),
        ),
    ):
        labels = {"rightquarter": "45°", "right": "Profile", "front": "Front"}
        items = [
            ("dt" + key + v, labels[v] + "   ·   " + title)
            for v in views
            for key, title in keys
        ]
        tiles("fit-" + part, items, box[2:], crop=box[:2], cols=3)
    turns = [
        [
            ("rightquarter", "45 R"),
            ("right", "Side R"),
            ("rear", "Rear"),
            ("profile", "Side L"),
            ("quarter", "45 L"),
        ],
        [
            ("front", "Level"),
            ("lowleft", "Low L"),
            ("lowright", "Low R"),
            ("topleft", "High L"),
            ("topright", "High R"),
        ],
    ]
    for head, kind, w in ((True, "head", 228), (False, "body", 206)):
        names = diagnostic_names(head)
        for i, row in enumerate(turns):
            tiles(
                "fit-turn-dtfinal" + kind + "-" + str(i + 1),
                [(names[v], t) for v, t in row],
                (w, w * 3 // 2),
            )


if __name__ == "__main__":
    main()
