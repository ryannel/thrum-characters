"""Cross-evaluate a saved GLB with a second, fixed camera solution.

This writes a separate review table. It cannot update the viewer or replace
the native reports. The front coordinate frame, raw sensor and masks must match.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from assessment import read, require, evaluate, sha, verify_mesh, flatten
from make_heads import CACHE_ROOT, HERE, ROOT, name


def project(person, seed, tag, frame, out):
    root = CACHE_ROOT / "sheets" / person / f"{seed}-clean"
    os.environ["THRUM_MERGE_CACHE"] = str(root)
    os.environ["THRUM_MERGE_REPORT"] = str(root / "verified")
    sys.path[:0] = [str(ROOT/".cache/surface80/deps"), str(HERE.parent/"78-depth")]
    from run_pair import inputs, CACHE
    from native_shape import report
    require(root.resolve()==CACHE.resolve(), "Use a fresh worker for each case")
    s = inputs(person)
    folder = root / f"{tag}-10/sculpt"
    stamp, card = verify_mesh(root, folder, person, seed, 10)
    stored, _ = evaluate(person, seed, tag, [10])
    identity = read(root / (stamp["calibration"] + "-calibration.json"))
    probe = root / (frame + "-calibration.json")
    target = read(probe)
    for k in ("packs", "sheet", "camera", "fit"):
        require(identity["source"][k] == target["source"][k], "Different sensor pack or fit")
    require(target["cameras"]["front"] == card["cameras"]["front"], "Moving world origin")
    names = stamp["recipe"]["ordering"]
    require(set(names)==set(target["cameras"])==set(target["range"]), "Missing camera")
    digest = sha(probe)
    other = dict(card, cameras=target["cameras"], range=target["range"])
    rows = []
    for view in sorted(names, key=lambda x:x!="below"):
        old = read(folder / f"native-{view}.json")
        fresh = report(s, other, view, full=True, glb=folder/"head.glb")
        for field in ("limits", "source", "depthDomain", "normalDomain", "export", "neutralGlb", "portrait"):
            require(old[field] == fresh[field], "Mismatched " + field)
        require(fresh["camera"] == target["cameras"][view] and
                fresh["depthCalibration"] == target["range"][view], "Wrong camera or scale")
        row = flatten(person, 10, card["key"], view, fresh)
        baseline = next(r for r in stored if r["view"] == view)
        if digest == stamp["calibrationHash"]:
            require(all(baseline[k] == v for k,v in row.items()), "Same-frame drift")
        print(person, tag, view, "within", round(100*baseline["depth_within"], 2),
              "->", round(100*row["depth_within"], 2), "missing", baseline["missing"],
              "->", row["missing"], "angle", round(row["sharedAngleMedian"], 2), flush=True)
        rows.append(dict(fit=stamp["calibrationHash"], reference=digest,
                         depthMask=fresh["depthDomain"], normalMask=fresh["normalDomain"],
                         source=fresh["source"], glb=card["neutralGlb"]["sha256"], **row))
    require(len(rows) == 10 and sha(probe)==digest, "Incomplete or stale")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("person", type=name)
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument("--tag", type=name, required=True)
    cli.add_argument("--frame", type=name, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    project(args.person, args.seed, args.tag, args.frame, args.out)
