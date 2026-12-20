"""Assess a new colour-only expression prompt against the same seed and frozen ruler."""
import argparse
from expression import atlas, TEMPLATE
from skin_review import decision
from coverage import BASE, CACHE, Surface, Rig, probe
from study import key
import numpy as np


def audit(name, seed, variant, reason):
    folder = atlas.location(name, seed, variant) / "colour"
    checked = atlas.read(folder / "skin-review.json")
    original = atlas.ROOT / "sources" / name / "front.png"
    with atlas.recipe(seed, variant):
        source = atlas.reference(original, folder)
        plate = atlas.capture.plate(folder)
        atlas.capture.check(plate, "sheet", source)
    if checked["sheet"] != atlas.sha(plate) or checked["review"] != atlas.sha(folder / "review.json"):
        raise ValueError("Different review")
    if reason:
        decision(folder, checked, "replace", reason)
    cage = CACHE / name / "legacy/cage.npz"
    glb = BASE / name / "clay.glb"
    report = atlas.read(atlas.HERE.parent / "78-depth" / name / "coverage.json")
    if report["cage"] != atlas.sha(cage) or report["glb"] != atlas.sha(glb):
        raise ValueError("The reference ruler changed")
    body = np.load(cage)["body"]
    skin = Rig(glb).parts["Skin"]
    span = atlas.read(BASE / name / "report.json")["spanMm"]
    row = probe(name, folder, body, Surface(body), skin, span)
    row.update(ruler=report["glb"], cage=report["cage"],
               request=atlas.read(folder / "sheet-submission.json"),
               outcome=atlas.read(folder / "sheet-outcome.json"),
               decision=atlas.read(atlas.HERE / "skin-decisions.json").get(checked["review"]))
    atlas.save(atlas.HERE / "transfer" / name / (folder.parent.name + "-pose.json"), row)
    print(variant, "angles", row["ring"]["azimuth"], "poles",
          [round(row["views"][k]["pose"][4], 1) for k in ("above","below")],
          "support", {k: round(v["fraction"], 4) for k, v in row["coverage"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", type=key)
    cli.add_argument("seed", type=int)
    cli.add_argument("--reject", help="Reason for rejecting the new trial")
    args = cli.parse_args()
    prior = atlas.location(args.name, args.seed, "bare") / "colour"
    check = atlas.location(args.name, args.seed, TEMPLATE) / "colour"
    for item in ("inputs", "config", "model"):
        if atlas.read(prior / "sheet.json")[item] != atlas.read(check / "sheet.json")[item]:
            raise ValueError("Unmatched " + item)
    audit(args.name, args.seed, "bare", None)
    audit(args.name, args.seed, TEMPLATE, args.reject)

