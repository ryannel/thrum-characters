"""One trajectory for each screen metric, with the most consequential edits marked."""

from time import monotonic
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from drive115 import OUT, valid, write, read, digest
from cache100 import ROOT

C = (54, 209, 196)
A = (250, 186, 95)
D = (124, 181, 228)
INK = (231, 236, 231)
DIM = (163, 182, 193)
BG = (18, 29, 36)
RULE = (48, 64, 76)


def render(rows, out):
    im = Image.new("RGB", (1220, 888), BG)
    ink = ImageDraw.Draw(im)

    def text(x, y, s, size=18, color=INK, anchor="la"):
        ink.text(
            (x, y), s, font=ImageFont.load_default(size=size), fill=color, anchor=anchor
        )

    text(32, 23, "Where the open vowel changed", 34)
    text(
        32,
        76,
        "Same cameras across 29 reopened masters     /     Nessa      AA",
        21,
        DIM,
    )
    x = np.linspace(91, 1159, len(rows))
    changes = {
        5: "New targets",
        12: "Lip travel",
        19: "Dental seating",
        22: "Contour fit",
        26: "Before arch",
        27: "Arch fit",
    }
    for i, desc in changes.items():
        ink.line((x[i], 159, x[i], 806), RULE, width=2)
        text(
            x[i], 120 + 27 * (i in [12, 22, 27]), desc, 17, A if i == 27 else DIM, "ma"
        )

    def plot(top, title, values, ticks):
        text(32, top, title, 23)
        h = 192
        top += 49
        for t in ticks:
            y = top + h * (1 - (t - ticks[0]) / (ticks[-1] - ticks[0]))
            ink.line((86, y, 1171, y), RULE, width=1)
            text(72, y, f"{t:g}", 17, DIM, "rm")
        for vals, color, x0, name in values:
            ink.line((x0, top - 34, x0 + 24, top - 34), color, width=4)
            text(x0 + 32, top - 46, name, 19, color)
            y = top + h * (1 - (np.array(vals) - ticks[0]) / (ticks[-1] - ticks[0]))
            ink.line(list(zip(x, y)), color, width=3)
            for i, (u, v) in enumerate(zip(x, y)):
                r = 5 if i in (0, 26, 27, 28) else 3
                ink.ellipse((u - r, v - r, u + r, v + r), color)

    def series(k, group):
        return [
            (
                v[k][group[0]][group[1]]["posed"]
                if group[0] == "bands"
                else 100 * v[k][group[0]][group[1]]
            )
            for v in rows
        ]

    plot(
        196,
        "Profile error    /    mm RMS",
        [
            (series("aa_left", ("bands", "all")), C, 716, "Whole profile"),
            (series("aa_left", ("bands", "lower")), A, 948, "Lower region"),
        ],
        np.arange(0.0, 6.1, 1),
    )
    plot(
        517,
        "Opening overlap    /    %",
        [
            (series("aa_front", ("overlap", "opening")), C, 643, "Front"),
            (series("aa_low", ("overlap", "opening")), D, 781, "Below"),
            (series("aa_right45", ("overlap", "opening")), A, 946, "Right turn"),
        ],
        np.arange(50, 101, 10),
    )
    for j in list(range(0, len(rows) - 1, 4)) + [len(rows) - 1]:
        text(x[j], 772, str(j + 1), 16, DIM, "ma")
    text(
        32,
        821,
        "Each point is a saved revision. Lower profile error and higher overlap are better.",
        20,
    )
    text(
        32,
        851,
        "The vertical marks show selected changes. The final tongue refinement leaves these readings stable.",
        17,
        DIM,
    )
    im.save(out / "history.png")


def run(tag, source):
    out = OUT / valid(tag)
    out.mkdir()
    t = monotonic()
    p = OUT / valid(source)
    doc = read(p / "index.json")
    if digest(p / "config.json") != doc["config"]:
        raise ValueError("Check configuration")
    stages = []
    scores = []
    for n in doc["order"]:
        f = p / (valid(n) + ".json")
        d = read(f)
        if digest(f) != doc["files"][n] or digest(p / (n + ".npz")) != d["file"]:
            raise ValueError("Check projection receipts")
        stages.append(d["stage"])
        scores.append(d["results"])
    marks = {
        5: "performance_views",
        12: "travel",
        19: "seat",
        22: "contour",
        26: "corneal_surface",
        27: "paired_arch",
    }
    if len(stages) != 29 or any(stages[i] != n for i, n in marks.items()):
        raise ValueError("Study labels no longer match the history")
    render(scores, out)
    results = {}
    for case in scores[-1]:
        seen = [i for i in range(len(scores)) if case in scores[i]]
        if "bands" not in scores[-1][case]:
            continue
        for name in scores[-1][case]["bands"]:
            v = np.array([scores[i][case]["bands"][name]["posed"] for i in seen])
            lo = np.argmin(v)
            up = np.argmax(np.diff(v)) + 1
            down = np.argmin(np.diff(v)) + 1
            results[case + "_" + name] = dict(
                minimum=float(v[lo]),
                best=doc["order"][seen[lo]],
                last=float(v[-1]),
                largest_rise=stages[seen[up]],
                rise=float(v[up] - v[up - 1]),
                largest_fall=stages[seen[down]],
                fall=float(v[down] - v[down - 1]),
            )
    write(
        out / "changes.json",
        dict(source=source, receipt=digest(p / "index.json"), summary=results),
    )
    print(tag, round(monotonic() - t, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("source")
    run(**vars(cli.parse_args()))
