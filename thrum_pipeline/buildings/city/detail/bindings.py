"""Typeset original, reusable binding, jacket and page atlases for the shop."""

from functools import lru_cache
from importlib.util import find_spec
from math import cos, sin, pi
from pathlib import Path
from random import Random
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from .library import emit

PALETTE = [
    "44271f",
    "503126",
    "493425",
    "713e30",
    "883c29",
    "682f26",
    "502126",
    "4e3331",
    "242f2c",
    "30443c",
    "384235",
    "4f553b",
    "6f6751",
    "3d3027",
    "502c23",
    "502116",
    "30373f",
    "1e2b35",
    "31414c",
    "385051",
    "34292b",
    "694e3a",
    "956e3b",
    "927342",
    "a99b79",
    "81634b",
    "bbab83",
    "705542",
    "511f1a",
    "342623",
    "4b392f",
    "3c3830",
]
TITLES = [
    "FIELDS|OF|CHALK",
    "AN|ATLAS",
    "ROWAN",
    "BIRD|NOTES",
    "THE|OLD|COAST",
    "ON|LIGHT",
    "ISLAND|LIFE",
    "THE|ORCHARD",
    "DUSK",
    "SKETCH|BOOK",
    "SONGS",
    "UPLAND|WAYS",
    "RURAL|STUDIES",
    "OSIER",
    "THE|EAST|GATE",
    "DAYS|AT SEA",
    "ANNUAL|NOTES",
    "WINTER|BIRDS",
    "THE|WOOD|CARVER",
    "THE|NORTH",
    "SMALL|HOURS",
    "LAKES",
    "RAIN|WATER",
    "THE|INK|MAKER",
    "ON|FORM",
    "NIGHT|ROADS",
    "SALT|WIND",
    "PLANT|LORE",
    "MINOR|WORKS",
    "AN|INDEX",
    "RED|EARTH",
    "LETTERS",
]
NAMES = [
    "BELL",
    "PENN",
    "ARDEN",
    "POOLE",
    "MILNE",
    "A. HART",
    "S. LIN",
    "DAY",
    "WOOD",
    "ROY",
    "WILDE",
    "GREY",
    "KAY",
    "BIRCH",
    "HILL",
    "WREN",
]
COLUMNS = 16
COUNT = 64


def fonts():
    root = Path(find_spec("matplotlib").origin).parent / "mpl-data/fonts/ttf"
    return tuple(
        root / (s + ".ttf")
        for s in ("DejaVuSerif", "DejaVuSerif-Bold", "DejaVuSerif-Italic", "DejaVuSans")
    )


@lru_cache(maxsize=180)
def face(size, style=0):
    return ImageFont.truetype(str(fonts()[style]), size)


def centered(g, xy, value, width, size, color, style=0):
    while size > 6 and g.textlength(value, font=face(size, style)) > width:
        size -= 1
    g.text(xy, value, color, font=face(size, style), anchor="mm")


def ornament(g, x, y, r, color):
    for i in range(8):
        t = i * pi / 4

        def at(a, f):
            return (x + cos(t + a) * r * f, y + sin(t + a) * r * f)

        g.polygon([at(0, 0.15), at(-0.26, 0.59), at(0, 1), at(0.26, 0.59)], fill=color)
    g.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)


def edition(i):
    seed = Random((i % 32) + 7709)
    author = seed.choice(NAMES)
    base = PALETTE[(i * 5 + 17) % len(PALETTE)]
    if base in ("bbab83", "a99b79"):
        base = seed.choice(["623121", "705245", "342728"])
    return TITLES[(i * 11 + 3) % 32], author, base


def tile(i, back=False):
    seed = Random("Binding " + str(i))
    ink = "#" + seed.choice(["d7b66e", "d6b071", "cdaf73", "bb934a", "c8a05a"])
    t, author, color = edition(i)
    base = "#" + color
    cover = Image.new("RGB", (256, 368), base)
    g = ImageDraw.Draw(cover)
    for n in (16, 20, 27):
        g.rectangle((n, n, 256 - n, 368 - n), outline=ink, width=1 if n != 20 else 2)
    for x in (33, 223):
        for y in (33, 335):
            ornament(g, x, y, 10, ink)
    if back:
        ornament(g, 128, 184, 19, ink)
        for radius in (35, 38):
            g.ellipse(
                (128 - radius, 184 - radius, 128 + radius, 184 + radius), outline=ink
            )
        return cover
    centered(g, (128, 62), author, 162, 16, ink, 2)
    for n, line in enumerate(t.split("|")):
        centered(g, (128, 108 + n * 31), line, 175, 29, ink)
    if i % 3:
        for a in range(18):
            f = a * 2 * pi / 18
            ornament(g, 128 + 43 * cos(f), 247 + 43 * sin(f), 6, ink)
        ornament(g, 128, 247, 26, ink)
    else:
        for j in range(31):
            q = 14 + seed.randint(-7, 7)
            g.line(
                [
                    (40 + k, 248 + j * 1.55 + sin(k * 0.036) * q - k * 0.18)
                    for k in range(175)
                ],
                ink,
            )
    centered(g, (128, 316), "MARCH    PRESS", 200, 10, ink)
    return cover


def weather(a, seed, cell):
    h, w = a.shape[:2]
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[:h, :w]
    xx = (x % cell[0]) / cell[0]
    yy = (y % cell[1]) / cell[1]
    d = np.minimum(np.minimum(xx, 1 - xx), np.minimum(yy, 1 - yy))

    def fog(f):
        return cv2.resize(
            rng.standard_normal((h // f, w // f), np.float32),
            (w, h),
            interpolation=cv2.INTER_CUBIC,
        )

    fleck = fog(1)
    wear = np.clip((0.65 + fleck * 0.39 + fog(7)) * 0.235 * np.exp(-d * 41), 0, 0.81)
    tone = 0.989 + fog(39) * 0.052 + fog(6) * 0.035 + fleck * 0.057
    col = a.astype(np.float32)
    col = col * tone[:, :, None] + wear[:, :, None] * 115
    return np.clip(col, 0, 255).astype(np.uint8)


def open_book(out):
    spread = Image.new("RGB", (1536, 1088), "#dfd2b7")
    g = ImageDraw.Draw(spread)
    for j in (0, 1):
        x = j * 768
        centered(
            g, (x + 382, 75), "T H E    W I N T E R    A T L A S", 570, 15, "#715e48"
        )
        centered(g, (x + 386, 1003), str(58 + j), 200, 20, "#5e4937")
        y = 123
        if not j:
            centered(g, (x + 384, 161), "VI", 300, 29, "#3b3128")
            centered(g, (x + 384, 226), "The northern reaches", 592, 37, "#46362c", 2)
            ornament(g, x + 384, 300, 17, "#53463a")
            y = 369
        else:
            for a in range(164):
                v = a * 0.7
                g.line(
                    [
                        (
                            x + 115 + i,
                            302
                            + v
                            + (0.273 * v - 47) * sin(i * 0.018)
                            - 0.134 * i
                            + 10 * sin(i * 0.057 + v * 0.051),
                        )
                        for i in range(535)
                    ],
                    "#564730",
                    width=1,
                )
            g.rectangle((x + 87, 130, x + 680, 445), outline="#6c5a43", width=2)
            centered(
                g,
                (x + 384, 476),
                "Plate 14    •    The bay in November",
                580,
                16,
                "#3d3125",
                2,
            )
            y = 528
        paragraphs = [
            [
                "The old atlas marks two roads to the sea. One runs straight from the post house to the landing stage. The other turns north at the chapel and follows the boundary wall for nearly a mile before it takes to the sand.",
                "On my first visit I chose the longer road. I could see a line of smoke moving across the grey fields below me. From that distance the little train seemed to travel in silence. Only when it reached the bridge did I hear the wheels.",
                "There were nine boats in the bay, their names painted in an even hand on the stern. All except one faced out to sea. A man in a brown coat was carrying baskets down the steps, balancing each new load on his shoulder with a single movement.",
                "I sat on the wall to draw the curve of the harbour. The light came over the hill in strips, uncovering first the roofs, then the gardens and at last the line of pale stones by the water.",
            ],
            [
                "By eleven the tide had turned. Where the stones had been I could now see only the tops of the wooden stakes. The boats lifted and turned one by one until all nine stood in a row against the current.",
                "A girl from the ferry office brought me an old survey sheet. Her grandfather had worked on it each winter for thirty years. The paper had split at every fold and someone had sewn the corners to a piece of white linen.",
                "We spread it out on the table and held it down with our cups. A thin blue line passed through the centre of the kitchen garden, showing where the river had run in his childhood.",
            ],
        ][j]
        for paragraph in paragraphs:
            line = ""
            start = True
            for word in paragraph.split() + [None]:
                test = (line + " " + word).strip() if word else None
                if test and g.textlength(test, font=face(17)) < 575 - 24 * start:
                    line = test
                    continue
                g.text(
                    (x + 92 + (24 if start else 0), y), line, "#42352a", font=face(17)
                )
                line = word
                start = False
                y += 23
            y += 5
        if y > 992:
            raise ValueError("Text crossed the page footer")
    emit(out, "Spread", np.asarray(spread)[:, :, ::-1], 96)


def generate(out):
    for key, back in [("Jackets", False), ("Backs", True)]:
        jackets = Image.new("RGB", (2048, 1472))
        for i in range(32):
            jackets.paste(tile(i, back), (i % 8 * 256, i // 8 * 368))
        emit(out, key, weather(np.asarray(jackets), 84, (256, 368))[:, :, ::-1], 96)
    open_book(out)
