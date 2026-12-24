"""Run a fixed multi-actor evaluation. Seal development before opening the blind subject.

A seal identifies an experiment, not an accepted character. Rejections,
uncertainty and contact failures are findings. Do not retry a held subject to
choose a more flattering method.
"""

import argparse
import importlib.metadata
import os
from pathlib import Path
import platform
import sys
from time import monotonic
import cv2

from archive101 import CACHE
from cache100 import ROOT, valid, folder, digest, read, write
from capture101 import ACTIONS, ANCHOR, ANGLES
from take100 import observation, PINS
from fixtures import DEV, BLIND, build, broad, layers, inspect, TEMPLATE, name
from material_poses import fixtures as refine
import playback
import crossview
from history import register, open_run
from harness.observe import FACE, WEIGHTS
from inspection.records import signature, stream

OPTIONS = dict(
    level=2,
    steps=14,
    loops=3,
    gain=1.38,
    bound=0.58,
    fit=["front"],
    views=list(ANGLES),
    gestures=list(ACTIONS),
    template=TEMPLATE.name,
)
STAGES = ("stock", "broad", "folds", "refined")
EDGES = {
    "whole": ("stock", "refined"),
    "coarse": ("stock", "broad"),
    "layer": ("broad", "refined"),
    "feedback": ("folds", "refined"),
}
ZONES = {
    "brow": ["forehead.R", "brow.R"],
    "smile": ["outer_eye.R", "malar.R"],
    "aa": ["corner.R", "mandible.R"],
}


def code():
    """Snapshot repository modules that can run in this study."""
    roots = [
        ROOT / "pipeline",
        *[
            ROOT / "proof" / s
            for s in ("83-body", "98-sculpt", "100-cast", "101-alignment")
        ],
    ]
    files = [
        f
        for root in roots
        for f in root.rglob("*.py")
        if not set(f.relative_to(root).parts) & {"__pycache__", ".venv", ".cache"}
    ]
    files += list((ROOT / "templates").glob("*.json")) + [
        TEMPLATE,
        TEMPLATE.with_name("base.obj"),
        PINS,
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def loaded():
    files = set()
    for module in list(sys.modules.values()):
        p = getattr(module, "__file__", None)
        if not p or not p.endswith(".py"):
            continue
        path = Path(p).resolve()
        if path.is_relative_to(ROOT) and path.relative_to(ROOT).parts[0] in (
            "pipeline",
            "proof",
        ):
            files.add(str(path.relative_to(ROOT)))
    return sorted(files)


def environment():
    if not os.getenv("THRUM_OFFLINE") == "1" or not os.getenv("HF_HUB_OFFLINE") == "1":
        raise RuntimeError("Run with offline switches")
    if digest(FACE) != WEIGHTS[FACE]:
        raise ValueError("Check landmark model")
    packages = {
        n: importlib.metadata.version(n)
        for n in ("numpy", "scipy", "mediapipe", "bpy", "Pillow")
    }
    packages.update(
        python=platform.python_version(),
        opencv=cv2.__version__,
        machine=platform.machine(),
    )
    return dict(
        versions=packages,
        landmarks=WEIGHTS[FACE],
        options=OPTIONS,
        development=list(DEV),
        held=[BLIND],
        stages=list(STAGES),
        edges={k: list(v) for k, v in EDGES.items()},
    )


def evidence(actor, features=False):
    """Fingerprint raw evidence without reading any landmark or score in the blind set."""
    result = {}
    for k in (ANCHOR, *ACTIONS):
        for view in ANGLES:
            key = name(actor, k, view)
            record, _ = observation(key, "portrait")
            if features:
                meta = read(folder(key) / "features.json")
                if (
                    meta["model"] != WEIGHTS[FACE]
                    or meta["sha256"] != digest(folder(key) / "features.npz")
                    or meta["version"] != importlib.metadata.version("mediapipe")
                    or meta["source"] != record["source"]["image.png"]
                ):
                    raise ValueError("Changed landmarks")
                record["tracking"] = meta["sha256"]
            result[key] = signature(record)
    return result


def compare_lock(expected, value):
    if signature(expected) != signature(value):
        raise ValueError("Changed frozen protocol, evidence or evaluated files")


def record(root):
    return dict(
        sha=digest(root / "sequence.blend"),
        film=digest(root / "orbit.mp4"),
        report=digest(root / "result.json"),
        sheet=digest(root / "stops.jpg"),
    )


def manifest(actor, label, split):
    """Reconstruct receipts independently, including silent skips and adverse findings."""
    base = actor + label
    out = CACHE / base
    cfg = read(out / "refined.json")
    if actor != cfg["actor"] or digest(out / "basis.npz") != cfg["basis"]:
        raise ValueError("Changed fixture")
    expected = {f"{k}/{v}" for k in ACTIONS for v in ANGLES}
    receipts = {}
    for stage in STAGES:
        data, info = open_run(base + stage)
        if (
            set(data["cases"]) != expected
            or data["actor"] != actor
            or data["stage"] != stage
            or data["split"] != split
            or data["asset"] != cfg[stage]
            or cfg[stage] != digest(out / (stage + ".blend"))
        ):
            raise ValueError("Wrong actor, stage, view set or source")
        for key, row in data["cases"].items():
            if row["fitted"] != (key.endswith("/front")):
                raise ValueError("Crossed the camera split")
            if "rejected" not in row and not {"detail", "plate"} <= row.keys():
                raise ValueError("Missing evidence")
        receipts[stage] = info
    play = record(out / "refinedplay")
    animation = read(out / "refinedplay/result.json")
    if (
        animation["master"] != cfg["refined"]
        or play["sha"] != animation["sequence"]
        or play["film"] != animation["movie"]
    ):
        raise ValueError("Check playback receipt")
    cross = {}
    for k in ACTIONS:
        if all("rejected" not in data["cases"][k + "/" + v] for v in ANGLES):
            path = CACHE / (base + "cross" + k)
            cross[k] = {
                x.name: digest(x)
                for x in [path / "cross.json", *[path / (z + ".jpg") for z in ZONES[k]]]
            }
    return dict(
        actor=actor,
        split=split,
        base=base,
        assets=receipts,
        play=play,
        cross=cross,
        configuration=digest(out / "refined.json"),
        inputs=evidence(actor, True),
        contact_frames=animation["contact_frames"],
        frames=animation["frames"],
        rejected={
            k: z["rejected"] for k, z in data["cases"].items() if "rejected" in z
        },
    )


def trial(actor, label, split, lock=None):
    if (actor in DEV) != (lock is None) or actor not in (*DEV, BLIND):
        raise ValueError("Check split")
    tick = monotonic()
    base = valid(actor + label)
    out = CACHE / base
    out.mkdir(exist_ok=False)
    if lock:
        write(out / "frozen.json", dict(protocol=lock))
    cfg = build(actor, out, OPTIONS["level"])
    broad(out, cfg)
    layers(out, cfg)
    cfg = refine(
        base, "refined", **{k: OPTIONS[k] for k in ("loops", "gain", "bound", "level")}
    )
    for stage in STAGES:
        report = inspect(out, cfg, stage, base + stage, OPTIONS["level"], split=split)
    for k, (a, b) in EDGES.items():
        register(base + k, base + b, base + a)
    for k in ACTIONS:
        if any("rejected" in report["cases"][k + "/" + v] for v in ANGLES):
            continue
        crossview.run(base + "cross" + k, k, fixture=base, regions=ZONES[k])
    playback.run(base, steps=OPTIONS["steps"])
    item = manifest(actor, label, split)
    print(actor, "seconds", round(monotonic() - tick, 2), item["rejected"], flush=True)
    return item


def batch(label, split, actors, lock=None):
    name = valid("series" + label + split)
    path = CACHE / name
    path.mkdir(exist_ok=False)
    begin = monotonic()
    env = environment()
    files = code()
    write(
        path / "begin.json",
        dict(
            split=split,
            actors=list(actors),
            environment=env,
            snapshot=signature(files),
            lock=lock,
        ),
    )
    reports = {}
    try:
        for actor in actors:
            reports[actor] = trial(actor, label, split, lock)
            write(path / (actor + ".json"), reports[actor])
        dependencies = loaded()
        if set(dependencies) - files.keys():
            raise ValueError(
                "Untracked modules " + repr(set(dependencies) - files.keys())
            )
        current = code()
        receipt = {f: files[f] for f in dependencies if f in files}
        receipt.update({k: v for k, v in files.items() if not k.endswith(".py")})
        compare_lock(receipt, {f: current[f] for f in receipt})
        result = dict(
            label=label,
            split=split,
            actors=list(actors),
            lock=lock,
            environment=env,
            files=receipt,
            results=reports,
            seconds=round(monotonic() - begin, 2),
        )
        write(path / "series.json", result)
        print(
            name,
            result["seconds"],
            "modules",
            len(receipt),
            signature(result),
            flush=True,
        )
        return result
    except Exception as exc:
        write(
            path / "failure.json",
            dict(
                exception=type(exc).__name__,
                completed=list(reports),
                seconds=round(monotonic() - begin, 2),
            ),
        )
        raise


def sealed(development):
    base = CACHE / valid("series" + development + "development")
    run = read(base / "series.json")
    if (
        run["split"] != "development"
        or run["actors"] != list(DEV)
        or run["lock"] is not None
        or run["label"] != development
    ):
        raise ValueError("Incomplete development")
    compare_lock(run["environment"], environment())
    current = code()
    compare_lock(run["files"], {f: current[f] for f in run["files"]})
    for actor in DEV:
        compare_lock(run["results"][actor], manifest(actor, development, "development"))
    return dict(
        development=development,
        results=signature(run),
        files=run["files"],
        protocol=run["environment"],
        held={BLIND: evidence(BLIND)},
    )


def main(action, label, development=None, seal=None):
    valid(label)
    if action == "develop":
        if development or seal:
            raise ValueError("Development needs no seal")
        return batch(label, "development", DEV)
    if not development:
        raise ValueError("Name the completed development run")
    if action == "seal":
        payload = sealed(valid(development))
        dest = CACHE / valid("seal" + label)
        dest.mkdir(exist_ok=False)
        with (dest / "protocol.json").open("xb") as f:
            f.write(stream(payload))
        print("frozen", label, signature(payload), flush=True)
        return payload
    if not seal:
        raise ValueError("Supply the committed SHA-256 protocol identifier")
    dest = CACHE / valid("seal" + label)
    if digest(dest / "protocol.json") != seal:
        raise ValueError("Wrong freeze")
    payload = read(dest / "protocol.json")
    compare_lock(payload, sealed(valid(development)))
    with (dest / "started.json").open("xb") as f:
        f.write(stream(dict(frozen=seal, actor=BLIND)))
    output = batch(label, "holdout", [BLIND], seal)
    if set(output["files"]) - set(payload["files"]):
        raise ValueError("New code paths in held evaluation")
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("develop", "seal", "transfer"))
    cli.add_argument("label")
    cli.add_argument("--development")
    cli.add_argument("--seal")
    main(**vars(cli.parse_args()))
