"""Measure edge leakage on the separately generated painted turn. Keep the approved set intact."""

import argparse
from contextlib import redirect_stdout
import json
import subprocess
import sys
import bank
import layouts
from sculpt.store import Cache, encode


def run(intake, parent):
    name, role = "orla", parent + "maps"
    bank.LOCK = bank.HERE / "cut-sources.json"
    layouts.PARENTS[role] = parent
    bank.TITLES.update(
        inlaymaps="Paint · fields",
        inlay="Painted material IDs · 8K edit",
        hipmaps="Clear hips · fields",
        hip="Clear hip request · 8K edit",
    )
    # Bind the study-only registry before importing the unchanged Phase 1 adapter.
    from fields import sheet, orientation
    from seam_review import inspect
    from reference_views import load, decode
    from sets import rough_results
    from footprint import evaluate

    if intake:
        from alternate import planned

        for layer in ("depth", "normal"):
            group = role + "-" + layer
            if planned(group)[0] != bank.read(
                bank.receipt(name, group) / "submission.json"
            ):
                raise ValueError("Field request differs")
        bank.register(name, role, True)
    bank.publish([name], only=[parent, role])
    poses = sheet(name, role)
    axes = orientation(poses)
    if "unknown" in axes.values():
        raise ValueError(f"Unresolved map axes {poses}")
    catalog = bank.REVIEW / "catalog.json"
    stamp = bank.read(catalog)[name][role]["key"]
    row = load(stamp)
    if axes != row["inputs"]["axes"]:
        raise ValueError("Different sign check")
    cache = Cache(bank.BANK, False)
    evidence = {}
    for angle, frame in row["frames"].items():
        evidence[angle], shown = inspect(decode(row, angle), frame["box"])
        frame["images"]["bend"] = bank.image(cache, shown)
    tag = parent + "-edge"
    row.update(role=tag, source=stamp, edges=evidence)
    code = cache.blob(encode(row), "json").split(".")[0]
    with bank.updating(catalog) as index:
        index[name][tag] = dict(
            key=code,
            kind="body",
            title="Paint · normal changes"
            if parent == "inlay"
            else "Clear hips · normal changes",
            views=row["views"],
        )
    rough = rough_results(name, role)
    builds = {k: v["key"] for k, v in rough["models"].items()}
    output = subprocess.run(
        ["node", "proof/81-sculpt/validate.mjs", "-"],
        input=json.dumps(dict(subject=name, builds=builds, issues=[])),
        cwd=bank.ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    survey = evaluate(name, role)
    return dict(
        field=stamp,
        edges=code,
        axes=axes,
        checks=poses,
        bands=evidence,
        rough=rough,
        validated=json.loads(output.stdout),
        survey=survey,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", choices=["inlay", "hip"])
    cli.add_argument("--intake", action="store_true")
    args = cli.parse_args()
    with redirect_stdout(sys.stderr):
        result = run(args.intake, args.parent)
    print(json.dumps(result, indent=2, allow_nan=False))
