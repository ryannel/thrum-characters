"""Cross the independent edit guards. An unobservable edge cannot pass."""

import argparse
from PIL import Image, ImageDraw
from collections import Counter
import numpy as np
from plates import label, BG, MUTED, AMBER, MINT, INK
from correspond import BASE, checksum, write, valid, read
from archive101 import CACHE

COLS = ("prior", "seen", "still", "info", "pair")
HEAD = ("Original", "Smile first", "Jaw instruction", "Three inputs", "Two angles")
ROWS = ("aa_low", "ee_low", "aa_right45", "ee_right45", "aa_fixturea", "aa_fixtureb")
NAMES = ("Ah below", "Ee below", "Ah turn", "Ee turn", "Ah turn · A", "Ah turn · B")
DANGER = (241, 153, 140)
GRAY = (40, 52, 61)


def judge(r):
    if not r["pose"]["reliable"]:
        return "Pose", ["Pose"]
    a = r["offset"]
    med = [x["median"] for x in r["sensitivity"] if x["eligible"]]
    weak = not a["eligible"] or len(med) != 9 or np.ptp(med) > 3.0
    tests = r["tests"]
    unknown = tests["injected"] < 4 or tests["columns"] < 12
    issues = []
    if r["action"]["state"] != "screened":
        issues.append("Expression" if r["action"]["state"] == "excess" else "Unclear")
    if weak:
        issues.append("No edge")
    elif a["p90"] > 6:
        issues.append("Tooth edge")
    if unknown:
        issues.append("Weak cavity")
    elif tests["margin"] >= 4:
        issues.append("Cavity")
    if not r.get("texture"):
        issues.append("No texture")
    elif not 0.67 <= r["texture"]["3.0"]["ratio"] <= 1.5:
        issues.append("Texture")
    return issues[0] if issues else "Review", issues


def run(tag, source="exposure4"):
    path = CACHE / valid(source) / "edits.json"
    d = read(path)
    out = BASE / valid(tag)
    out.mkdir()
    frame = Image.new("RGB", (1140, 610), BG)
    b = ImageDraw.Draw(frame)
    label(b, (23, 18), "Upper tooth position during speech", 29, INK, True)
    label(
        b,
        (24, 56),
        "Signed median shift from the smile in registered pixels. The first reason to hold each edit appears below.",
        18,
        MUTED,
    )
    for i, name in enumerate(HEAD):
        label(b, (192 + 185 * i, 103), name, 19, INK, True)
    rows = {}
    total = Counter()
    for j, key in enumerate(ROWS):
        cells = rows[key] = {}
        y = 138 + 67 * j
        label(b, (22, y + 17), NAMES[j], 19, INK, True)
        for i, k in enumerate(COLS):
            x = 178 + i * 185
            if k not in d[key]:
                continue
            r = d[key][k]
            why, bad = judge(r)
            cells[k] = dict(flags=bad, review=not bad)
            if not bad:
                total[k] += 1
            color = GRAY if bad else (30, 69, 67)
            b.rounded_rectangle((x, y, x + 178, y + 60), radius=6, fill=color)
            offset = r.get("offset", {})
            value = offset.get("median") if offset.get("eligible") else None
            s = "—" if value is None else ("0" if value == 0 else f"{value:+g}")
            label(b, (x + 13, y + 3), s, 21, INK, True)
            label(
                b,
                (x + 13, y + 31),
                why,
                16,
                (
                    MINT
                    if not bad
                    else (
                        AMBER
                        if why in ("Texture", "No edge", "Weak cavity", "Pose")
                        else DANGER
                    )
                ),
            )
    label(
        b,
        (23, 559),
        "Review means the edit cleared these screens. It still needs a likeness check. A and B are separate development subjects.",
        16,
        MUTED,
    )
    frame.save(out / "overview.png")
    print({k: total[k] for k in COLS})
    write(
        out / "matrix.json",
        dict(source=checksum(path), rows=rows, counts={k: total[k] for k in COLS}),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="exposure4")
    run(**vars(cli.parse_args()))
