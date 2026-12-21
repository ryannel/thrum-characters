"""Use the Phase 1 solver unchanged. The withheld cameras never enter the solve."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from PIL import Image
from bank import LOCK, ROOT, TITLES, layout, read, sources, verify
from measure import CARDINAL, YAW
from fields import canonical_sources
from bank import filehash
from sculpt.job import run

HOME = ROOT / ".cache/sculpt81"


def recipe(name, role, spec, count=None):
    grid, names = layout(role)
    height = spec["height"]
    with Image.open(sources(name, role)["colour"]) as im:
        aspect = (im.width / grid[0]) / (im.height / grid[1])
    fit = names
    if count == 8 and len(names) != 8:
        raise ValueError("This test needs the level eight")
    if count == 4:
        fit = CARDINAL
    if count == 6:
        fit = CARDINAL + ["L 45", "R 135"]
    if count == "front6":
        fit = CARDINAL + ["L 45", "R 45"]
    if count == "rear6":
        fit = CARDINAL + ["L 135", "R 135"]
    if not set(fit) <= set(names):
        raise ValueError("Missing selected view")
    data = dict(
        subject=f"{name}-{role}",
        title=name.title() + " · " + TITLES.get(role, role),
        task="2.2",
        inputs={("sheet" if k == "colour" else k): v for k, v in spec["files"].items()},
        layout=list(grid),
        pixels=[round(600 * aspect), 600],
        range=1.0,
        cameras=[dict(name=k, angle=[YAW[k], 0], span=height) for k in names],
        bounds=[0.68, height * 0.55, 0.39],
        step=0.009,
        fit=fit,
        scale=f"{height} m design height",
        rights="Private study · Nano Banana 3 · no open grant",
        decision=f"{len(fit)} fit. Unused angles retain nominal directions. Each silhouette supplies its centre and height. Predicted range, assumed scale.",
        stages=[
            dict(
                id="strict",
                label="Strict outlines",
                settings={},
                note="Intersection of the selected silhouettes, no human template.",
            ),
            dict(
                id="depth",
                label="Depth only",
                settings=dict(slopes=0),
                parent="strict",
                note="Four relative range updates from the strict seed.",
            ),
            dict(
                id="both",
                label="Depth + normals",
                settings={},
                parent="strict",
                note="Add normal slopes to the same seed. Inspect missing arms and fingers.",
            ),
        ],
    )
    if len(fit) > 4:
        data["alignment"] = dict(anchors=CARDINAL, step=0.018)
        data["stages"].insert(
            1,
            dict(
                id="nominal",
                label="Before alignment",
                nominal=True,
                settings={},
                note="Nominal intersection scored in the adjusted cameras.",
            ),
        )
        data["stages"] += [
            dict(
                id="relaxed",
                label="Allow one miss",
                settings=dict(rank=1),
                note="One silhouette can disagree. Look for excess shape.",
            ),
            dict(
                id="fit",
                label="Relaxed fit",
                settings={},
                parent="relaxed",
                note="Fit depth and normals on the more permissive volume.",
            ),
        ]
    return data


def study(name, role, count=None, plan=False, home=HOME):
    spec = read(LOCK)[name][role]
    verify(name, role, spec)
    data = recipe(name, role, spec, count)
    paths = canonical_sources(name, role, spec)
    if paths["normal"] != sources(name, role)["normal"]:
        data["inputs"]["normal"] = filehash(paths["normal"])
        data["decision"] += " Normal axes corrected from the raw map."
    with tempfile.TemporaryDirectory() as tmp:
        for k, p in paths.items():
            (Path(tmp) / (("sheet" if k == "colour" else k) + ".png")).symlink_to(p)
        return run(data, home, source=Path(tmp), plan=plan)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    cli.add_argument("role")
    cli.add_argument("--plan", action="store_true")
    cli.add_argument("--counts", nargs="+", type=int, choices=[4, 6, 8])
    args = cli.parse_args()
    for count in args.counts or [None]:
        report = study(args.name, args.role, count, args.plan)
        print(json.dumps(report), flush=True)
        if report["issues"]:
            sys.exit(1)
