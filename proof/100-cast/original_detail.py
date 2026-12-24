"""Audit what an H3 edit changed using three independent Krea parent frames.

Native pixel windows without sharpening, resampling, colour work or warping.
Only the quantitative test can search a small translation per patch.
"""

import numpy as np
from cache100 import proof, folder, read, REVIEW, digest, photo, write
from portraits import capture
from frequency import contrast, matched
from studio import board
import cv2

PAIRS = (("hero", "clear"), ("heroturn", "clearturn"), ("heroside", "clearside"))


def patches(parent):
    im = proof(parent)
    p = capture(parent)["marks"][:, :2] * im.size - 0.5
    # Positions on the nearer cheek and temple, away from hair and lashes.
    for name, i, offset in (
        ("malar", 50, (0, -11)),
        ("temple", 33, (-60, 80)),
        ("forehead", 151, (-48, -65)),
    ):
        x, y = np.rint(p[i] + offset).astype(int)
        yield name, x, y


def crops():
    photos = [proof(k) for k in ("hero", "clear", "actsmile")]
    rows = [
        [im.crop((x - 180, y - 99, x + 180, y + 99)) for im in photos]
        for x, y in [(758, 854), (1265, 857), (815, 1040), (1020, 1270)]
    ]
    yield "parent", board(
        rows,
        ["Krea 2  ·  original", "H3  ·  hair removal", "H3  ·  smile"],
        "Nessa    /    Native pixels    ·    1 to 1",
    )
    rows = []
    for parent, edit in PAIRS[1:]:
        p = capture(parent)["marks"][:, :2] * proof(parent).size - 0.5
        for i in [33, 50]:
            x, y = np.rint(p[i]).astype(int)
            rows.append(
                [
                    proof(k).crop((x - 208, y - 84, x + 208, y + 112))
                    for k in (parent, edit)
                ]
            )
    yield "turns", board(
        rows,
        ["Krea 2  ·  angle studies", "H3  ·  hair removal"],
        "Additional parents    /    Native pixels",
    )


def run():
    out = REVIEW / "native"
    out.mkdir(exist_ok=True, parents=True)
    stats = {}
    checks = []
    for parent, edit in PAIRS:
        if read(folder(edit) / "plan.json")["inputs"] != {
            parent: digest(photo(parent))
        }:
            raise ValueError(f"{parent} is not the direct parent of {edit}")
        original = proof(parent)
        after = proof(edit)
        if original.size != after.size or original.size != (2048, 2560):
            raise ValueError("Check native scale")
        channels = [
            contrast(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY).astype("f"))
            for im in (original, after)
        ]
        report = {}
        row = []
        for zone, x, y in patches(parent):
            box = (int(x - 58), int(y - 58), int(x + 58), int(y + 58))
            stats_zone = matched(*channels, x, y, 58, shift=24)
            report[zone] = dict(stats_zone, box=box)
            row.extend([im.crop(box) for im in (original, after)])
            print(
                parent,
                zone,
                np.round(stats_zone["ratio"], 2),
                np.round(stats_zone["corr"], 2),
                stats_zone["translation"],
            )
        checks.append(row)
        stats[parent] = dict(
            sha=digest(photo(parent)), edit=digest(photo(edit)), patches=report
        )
    for name, im in crops():
        im.save(out / f"{name}.png")
    board(checks, ["Krea", "H3"] * 3, "Native    /    Cheek, temple, forehead").save(
        out / "zones.png"
    )
    write(out / "samples.json", stats)


if __name__ == "__main__":
    run()
