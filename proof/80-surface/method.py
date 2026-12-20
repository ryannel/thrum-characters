"""Fingerprint the full shared solver and the head adapter before comparison."""

import json
from record_pair import HERE, ROOT, digest


def fingerprint(tag):
    package = ROOT / "pipeline/depth"
    files = [*package.glob("*.py"), *package.glob("*.cpp")]
    files.extend(
        ROOT / "pipeline" / key
        for key in [
            "raster.cpp",
            "raster.py",
            "base.py",
            "turnaround/__init__.py",
            "turnaround/fields.py",
            "turnaround/skin_pass.py",
            "turnaround/skin_atlas.py",
            "turnaround/admit.py",
            "turnaround/inputs.py",
            "clay/registration.py",
        ]
    )
    files.extend(
        HERE / (key + ".py")
        for key in [
            "run_pair",
            "atlas",
            "condition_skin",
            "checkpoint",
            "inspect_pair",
            "align",
            "oblique",
            "front",
            "locked",
            "low_view",
            "mesh_store",
            "scan",
            "stamp",
            "single",
            "stages",
            "study",
            "third",
            "board",
            "trace_sheet",
            "publish_step",
            "publish_review",
            "record_pair",
            "method",
        ]
    )
    return dict(
        script="run_pair.py",
        tag=tag,
        test="One reviewed sheet, progressive observations in third.ORDER",
        files={str(f.relative_to(ROOT)): digest(f) for f in sorted(files)},
    )


def freeze(tag):
    path = HERE / "transfer" / (tag + "-method.json")
    doc = fingerprint(tag)
    if path.exists() and json.loads(path.read_text()) != doc:
        raise ValueError("This method changed. Keep the existing record and choose a new tag.")
    if not path.exists():
        path.write_text(json.dumps(doc, indent=2) + "\n")
    print(tag, digest(path))


if __name__ == "__main__":
    import sys

    freeze(sys.argv[1])
