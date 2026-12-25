"""Paired source interventions on the same visible columns of a rigid edge."""

import argparse
from time import monotonic
from PIL import Image, ImageDraw
from ray_plot import label, BG, MINT, AMBER, MUTED, INK
from inspect110 import OUT
from cache100 import verify, read, valid, digest, write, pin
from cross110 import CROSS, crossed, ARMS
from edit import h3

CELLS = ("closed", "info", "recast", "both")
PAIRS = (("closed", "info"), ("recast", "both"), ("closed", "recast"), ("info", "both"))


def contrast(c, row):
    for k in CELLS:
        if verify(c.name(k))["sha"] != row[k]["sha"]:
            raise ValueError("Check capture")
    for k in ARMS:
        t = crossed(c, k)
        if read(pin(t.label)) != h3(t.text, t.sources, t.size, t.seed):
            raise ValueError("Check experiment")
    flags = {k: row[k]["flags"] for k in CELLS}
    data = dict(flags=flags, review=[k for k in CELLS if not flags[k]])
    paired = {}
    for left, right in PAIRS:
        a = row[left].get("shared", {}).get(right)
        b = row[right].get("shared", {}).get(left)
        if a and b and a["eligible"] and b["eligible"]:
            if a["columns"] != b["columns"]:
                raise ValueError("Different support")
            paired[left + "_" + right] = dict(
                columns=a["columns"],
                before=a["median"],
                after=b["median"],
                p90_change=b["p90"] - a["p90"],
                absolute_change=abs(b["median"]) - abs(a["median"]),
            )
    data["paired"] = paired
    common = [row[k].get("common") for k in CELLS]
    if not all(q and q["eligible"] for q in common):
        return data
    if len(set(q["columns"] for q in common)) != 1:
        raise ValueError("Mismatched support")
    a, b, d, e = [q["mae"] for q in common]
    data.update(
        columns=common[0]["columns"],
        mae=[a, b, d, e],
        same_camera=(b - a + e - d) * 0.5,
        front=(d - a + e - b) * 0.5,
        interaction=(e - d) - (b - a),
    )
    return data


def run(tag, source):
    out = OUT / valid(tag)
    out.mkdir()
    t = monotonic()
    path = OUT / valid(source) / "edits.json"
    d = read(path)
    rows = {}
    board = Image.new("RGB", (1220, 214 + 69 * len(CROSS)), BG)
    ink = ImageDraw.Draw(board)
    label(
        ink,
        (20, 15),
        "Upper edge error    /    Same columns in all four edits",
        26,
        INK,
        True,
    )
    label(
        ink,
        (20, 57),
        "Mean absolute distance from the smile in registered pixels. Lower is closer. A dot marks edits ready for visual review.",
        18,
        MUTED,
    )
    for x, s in zip(
        (22, 244, 369, 493, 618, 743, 893, 1054),
        (
            "Case",
            "Columns",
            "Closed",
            "Smile",
            "New front",
            "Both",
            "Smile effect",
            "Front effect",
        ),
        strict=True,
    ):
        label(ink, (x, 106), s, 19, INK, True)
    for i, c in enumerate(CROSS):
        y = 144 + i * 69
        key = c.key
        r = rows[key] = contrast(c, d["results"][key])
        name = dict(nessa="Nessa", fixturea="A", fixtureb="B")[c.actor]
        title = (
            name
            + "   "
            + c.action.upper()
            + "   "
            + ("below" if c.view == "low" else "turn")
        )
        label(ink, (22, y + 3), title, 19, INK, True)
        print(
            key,
            r.get("columns"),
            [round(q, 2) for q in r.get("mae", [])],
            r["review"],
            flush=True,
        )
        if "mae" not in r:
            label(ink, (244, y + 3), "Weak common support", 19, AMBER)
            continue
        label(ink, (244, y + 3), str(r["columns"]), 19, MUTED)
        for j, k in enumerate(CELLS):
            color = MINT if k in r["review"] else INK
            label(
                ink,
                (369 + 125 * j, y + 2),
                "%.1f" % r["mae"][j] + ("  •" if k in r["review"] else ""),
                20,
                color,
            )
        for j, k in enumerate(("same_camera", "front")):
            label(
                ink,
                (893 + j * 161, y + 2),
                "%+.1f" % r[k],
                20,
                MINT if r[k] < 0 else AMBER,
                True,
            )
    label(
        ink,
        (22, board.height - 56),
        "Each effect averages two substitutions in this row. Negative values mean the edge moved closer to the smile.",
        18,
        MUTED,
    )
    board.save(out / "effects.jpg", quality=96, subsampling=0)
    sec = round(monotonic() - t, 2)
    write(
        out / "effects.json",
        dict(source=digest(path), cells=CELLS, rows=rows, seconds=sec),
    )
    print(tag, sec)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("source")
    run(**vars(cli.parse_args()))
