"""Check a rebuilt GLB and all fixed-camera comparisons byte for byte."""

import argparse
import json
from pathlib import Path
from assessment import CACHE_ROOT, evaluate, name, require, sha, verify_mesh


def replay(person, seed, stage, source, repeat):
    root = CACHE_ROOT / "sheets" / person / f"{seed}-clean"
    require(source != repeat, "Give the independent rebuild its own tag")
    folders = [root / f"{tag}-{stage:02d}" / "sculpt" for tag in [source, repeat]]
    for tag in (source, repeat):
        evaluate(person, seed, tag, [stage])
    first, second = [verify_mesh(root, p, person, seed, stage) for p in folders]
    require(first[0] == second[0], "Inputs, cameras, or method differ")
    require(first[1]["key"] == second[1]["key"], "Viewer mesh differs")
    files = ["complete.json", "head.glb", "solve.json", "search.json"]
    files.extend(f"native-{view}.json" for view in first[0]["recipe"]["ordering"])
    digests = {key: [sha(path / key) for path in folders] for key in files}
    differences = [item for item, (a, b) in digests.items() if a != b]
    return dict(
        person=person,
        stage=stage,
        seed=seed,
        original=source,
        replay=repeat,
        export=first[1]["key"],
        solver=first[1]["solverKey"],
        capture=first[0]["sheet"],
        calibration=first[0]["calibrationHash"],
        sha256=digests,
        differences=differences,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("person", type=name)
    parser.add_argument("source", type=name)
    parser.add_argument("repeat", type=name)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--stage", type=int, choices=range(1, 11), default=10)
    args = parser.parse_args()
    result = replay(args.person, args.seed, args.stage, args.source, args.repeat)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if result["differences"]:
        raise ValueError(f"Changed outputs {result['differences']}")
    print(args.person, result["export"], len(result["sha256"]), "identical files")


if __name__ == "__main__":
    main()
