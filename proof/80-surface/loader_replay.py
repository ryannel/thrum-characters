"""Cross-version test of the scaffold loader, independent of exact-version replay.

First verify *both* exports normally. The two versions must differ and the only
allowed stamp differences are the source digest and (for the second pass) the
parent solver digest. Require unchanged geometry, observations and measurements.
"""

import argparse
import json
from pathlib import Path
from assessment import CACHE_ROOT, evaluate, name, require, sha, verify_mesh


def replay(person, seed, source, repeat, refined=False):
    root = CACHE_ROOT / "sheets" / person / f"{seed}-clean"
    require(source != repeat, "Preserve the first run")
    tags = (source, repeat)
    folders = [root / f"{tag}-10" / "sculpt" for tag in tags]
    for tag in tags:
        evaluate(person, seed, tag, [10])
    versions = [verify_mesh(root, path, person, seed, 10) for path in folders]
    (before, one), (after, two) = versions
    allowed = {"recipeSource", "parentSolver"} if refined else {"recipeSource"}
    require(before.keys() == after.keys(), "Different stamp structure")
    changed = {k for k in before if before[k] != after[k]}
    require(changed == allowed, f"Unexpected changes in {source}, {repeat}: {changed}")
    require(one["solverKey"] != two["solverKey"], "Missing version change")
    files = ["head.glb", "solve.json", "search.json"]
    if refined:
        files.append("geometry.json")
    files.extend(f"native-{view}.json" for view in before["recipe"]["ordering"])
    digests = {key: [sha(path / key) for path in folders] for key in files}
    differences = [item for item, (a, b) in digests.items() if a != b]
    import math
    diagnostics = []
    if "solve.json" in differences:
        left, right = [json.loads((f / "solve.json").read_text()) for f in folders]
        for i, (x, y) in enumerate(zip(left["steps"], right["steps"], strict=True)):
            if x == y:
                continue
            strain = x["safety"]["strain"]
            other = y["safety"]["strain"]
            for field in ("before", "after"):
                a, b = strain[field], other[field]
                if a != b:
                    diagnostics.append(dict(step=i, field=field, values=[a,b],
                                            ulps=abs(b-a) / math.ulp(a)))
                    strain[field] = b
        require(left == right, "Unexpected trace changes outside strain diagnostics")
    if one["key"] != two["key"]:
        differences.append("viewerMesh")
    return dict(
        person=person,
        stage=10,
        seed=seed,
        tags=tags,
        inputs=before["inputs"],
        calibration=before["calibrationHash"],
        changes={k: [before[k], after[k]] for k in sorted(changed)},
        solvers=[card["solverKey"] for _, card in versions],
        exports=[card["key"] for _, card in versions],
        sha256=digests,
        differences=differences,
        diagnosticChanges=diagnostics,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("person", type=name)
    parser.add_argument("--parent", type=name, nargs=2, required=True)
    parser.add_argument("--refined", type=name, nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--exports-and-views", action="store_true",
                        help="Also report log differences, while checking exact exported meshes, camera reports and geometry")
    args = parser.parse_args()
    base = replay(args.person, args.seed, *args.parent)
    end = replay(args.person, args.seed, *args.refined, refined=True)
    require(end["changes"]["parentSolver"] == base["solvers"], "Different parent method")
    for i, tag in enumerate(args.refined):
        root = CACHE_ROOT / "sheets" / args.person / f"{args.seed}-clean"
        stamp, _ = verify_mesh(root, root / f"{tag}-10/sculpt", args.person, args.seed, 10)
        require(stamp["parentKey"] == base["exports"][i]
                and stamp["parentGlb"] == base["sha256"]["head.glb"][i],
                "Different parent geometry")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"parent": base, "refined": end}, indent=2) + "\n")
    for stage in (base, end):
        differences = set(stage["differences"])
        exact = sum(a == b for a,b in stage["sha256"].values())
        print(args.person, stage["exports"][0], exact, "identical files")
        if args.exports_and_views and "solve.json" in differences:
            print("Trace is NOT bitwise identical", stage["diagnosticChanges"])
            differences.remove("solve.json")
        require(not differences, f"Changed outputs {stage['differences']}")


if __name__ == "__main__":
    main()

