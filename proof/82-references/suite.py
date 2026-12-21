"""Rebuild supplementary viewer comparisons from approved references, or verify existing reports."""

import argparse
from contextlib import redirect_stdout
import json
import subprocess
import sys
from bank import BANK, ROOT, key, read
from reference_views import load
from sets import run, reviewed, DEVELOPMENT, TEST
from sculpt.store import atomic
import footprint
import framing
import offline_proof
import patches
import sampling
import validate_views


def write(path, data):
    atomic(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def refresh(names, group, deep):
    # Numerical stages print progress to stderr. Stdout is the public JSON report.
    exports = []
    for name in names:
        result = run(name)
        if result["issues"] or result.get("flags"):
            raise ValueError(result)
        print(name, "replayed", result["review"], flush=True)
        if deep:
            write(BANK / (name + "-cold.json"), offline_proof.prove(name))
        report = load(result["report"])
        survey = footprint.evaluate(name, report["roles"][2], approved=result["report"])
        write(BANK / (name + "-selected.json"), {"approved": survey})
        exports.append(validate_views.audit(name))
        print(name, "24 exports checked", flush=True)
    atomic(
        BANK / (group + "-views.jsonl"),
        b"".join((json.dumps(x) + "\n").encode() for x in exports),
    )
    for label, fn in [("patches", patches.evaluate), ("framing", framing.evaluate)]:
        write(BANK / (label + str(len(names)) + ".json"), {n: fn(n) for n in names})
    write(BANK / ("sampling" + str(len(names)) + ".json"), sampling.measure(names))


def collect(names, group, deep):
    size = str(len(names))
    samples = read(BANK / ("sampling" + size + ".json"))
    views = read(BANK / ("framing" + size + ".json"))
    window = read(BANK / ("patches" + size + ".json"))
    path = BANK / (group + "-views.jsonl")
    exports = [json.loads(line) for line in path.read_text().splitlines()]
    if [v["subject"] for v in exports] != list(names) or list(samples) != list(names):
        raise ValueError("Wrong validation group")
    result = {}
    approvals = reviewed()
    for name, export in zip(names, exports, strict=True):
        approval = approvals[name]
        report = approval["report"]
        wrap = key(dict(name=name, report=report, review=approval))
        source = load(report)
        if (
            load(wrap)["review"] != approval
            or source["name"] != name
            or source["evidence"] != approval["sources"]
        ):
            raise ValueError("Missing or different approval")
        area = read(BANK / (name + "-selected.json"))["approved"]
        if any(
            x["report"] != report for x in (area, views[name], samples[name], export)
        ):
            raise ValueError("Stale auxiliary result")
        if (
            samples[name]["set"] != wrap
            or source["keys"]["head"] != window[name]["head"]
        ):
            raise ValueError("Wrong head guide or set")
        if export["builds"] != {
            k: v["key"] for k, v in source["rough"]["models"].items()
        }:
            raise ValueError("Different rough fit")
        for code in [
            area["key"],
            views[name]["key"],
            *window[name]["keys"].values(),
            *export["support"].values(),
        ]:
            if load(code)["name"] != name:
                raise ValueError("Mismatched viewer entry")
        if sum(map(len, export["views"].values())) != 24:
            raise ValueError("Incomplete export check")
        entry = dict(
            set=wrap,
            report=report,
            cost=source["cost"],
            bodyNormals=source["bodyNormal"],
            fields=source["metrics"]["maps"],
            mouth=source["metrics"]["mouth"],
            body=source["metrics"]["body"],
            parts=source["metrics"]["parts"],
            rough=source["rough"]["models"],
            exports=export,
            sampling=samples[name],
            camera=views[name],
            cheeks=window[name],
            coverage=area,
        )
        if deep:
            cold = read(BANK / (name + "-cold.json"))
            for k in ("cold", "cached1", "cached2", "cached3", "restored"):
                if cold["results"][k]["review"] != wrap:
                    raise ValueError("Replay does not match approval")
            if cold["first"] != key(dict(name=name, report=report, review=None)):
                raise ValueError("Candidate changed")
            entry["replay"] = cold
        result[name] = entry
    check = subprocess.run(
        ["node", "proof/81-sculpt/validate.mjs", str(path)],
        cwd=ROOT,
        text=True,
        check=True,
        capture_output=True,
    )
    validation = json.loads(check.stdout)
    if validation["exports"] != 5 * len(names) or validation["errors"]:
        raise ValueError("Incomplete GLB check")
    return dict(views=24 * len(names), gltf=validation, subjects=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=["development", "cast"])
    cli.add_argument(
        "--collect",
        action="store_true",
        help="Recheck saved results after running the component scripts",
    )
    cli.add_argument(
        "--isolated",
        action="store_true",
        help="Also verify clean replay, damage and restoration in temporary trees",
    )
    args = cli.parse_args()
    names = DEVELOPMENT if args.group == "development" else DEVELOPMENT + TEST
    if not args.collect:
        with redirect_stdout(sys.stderr):
            refresh(names, args.group, args.isolated)
    print(
        json.dumps(collect(names, args.group, args.isolated), indent=2, allow_nan=False)
    )
