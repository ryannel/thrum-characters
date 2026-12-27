"""Build, proof and package a shop from an immutable set of observations."""

from pathlib import Path
from time import perf_counter
import os
import shutil
import subprocess
import sys

from ..contract import ROOT
from ..receipts import atomic_write_json, sha256_file
from ..buildings.city import engines, compile as street
from .capture import digest, inventory, read
from . import engine
from .fit import fit
from .library import configure

CITY = "thrum_pipeline.buildings.city"


def offline(log, *args):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        r = subprocess.run(
            [sys.executable, *map(str, args)],
            env={**os.environ, "THRUM_OFFLINE": "1"},
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if r.returncode:
        raise RuntimeError(f"Check {log}\n" + log.read_text()[-530:])


def signature():
    base = Path(__file__).parent
    paths = []
    for src in (base, base.parent / "buildings"):
        paths.extend(
            f for f in src.rglob("*") if f.suffix in (".py", ".mjs", ".html", ".json")
        )
    return digest(
        [(f.relative_to(ROOT).as_posix(), sha256_file(f)) for f in sorted(paths)]
    )


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha256_file(target) != sha256_file(source):
            raise ValueError(
                f"{target} was modified. Keep artist edits and use a new build."
            )
    else:
        shutil.copyfile(source, target)


def local_files(root):
    return {
        f.relative_to(root).as_posix(): sha256_file(f)
        for f in sorted(root.rglob("*"))
        if f.is_file()
    }


def source_bank(b, job):
    record = inventory(b, job)
    if record["missing"]:
        names = [v["name"] for v in record["frames"] if v["sha256"] is None]
        raise FileNotFoundError(
            f"Missing cached views {names}. Run asset plan. Build never generates pictures."
        )
    return [
        dict(
            name=v["name"],
            role=v["role"],
            sha256=v["sha256"],
            inputs=v["inputs"],
            origin=read((job / "refs" / v["name"]).with_suffix(".json")).get(
                "model", "local"
            ),
            receipt=sha256_file((job / "refs" / v["name"]).with_suffix(".json")),
        )
        for v in record["frames"]
    ]


def verify(folder, cooker=None, godot=True):
    """Check the files the game will receive, not just the intermediate geometry."""
    dest = folder / "package"
    report = folder / "checks"
    report.mkdir(exist_ok=True, parents=True)
    manifest = read(folder / "manifest.json")
    if manifest["files"] != local_files(dest):
        raise ValueError(
            "The package differs from the signed file list. Preserve edits and build separately."
        )
    masters = [dest / "master.blend"]
    assets = [dest / "building.glb", dest / "distant" / "far.glb"]
    if manifest["coverage"] == "walk":
        assets.append(dest / "exterior" / "building.glb")
        masters.append(dest / "exterior" / "master.blend")
    offline(
        report / "master.log",
        "-m",
        CITY + ".master_check",
        report / "master.json",
        *masters,
    )
    if not engines.run(assets, report / "imports.json", godot=godot):
        raise ValueError("Portable import failed")
    thrum = dest / "thrum"
    scene = read(thrum / "scene.json")
    model = read(dest / "building.json")
    if model["glb_sha256"] != scene["source"] or len(model["doors"]) != len(
        scene["doors"]
    ):
        raise ValueError("Stale scene metadata")
    engine_report = engine.audit(thrum, dest)
    atomic_write_json(report / "placement.json", engine_report)
    if not engine_report["passed"]:
        raise ValueError("Thrum placements differ from the master")
    outcome = dict(
        portable=True,
        masters=len(masters),
        godot=godot,
        scene=engine_report,
        thrum_cook=None,
    )
    if cooker:
        cook = engine.cook(
            cooker, thrum / "assets", folder / "cooked", report / "cook.json"
        )
        outcome["thrum_cook"] = dict(
            executable_sha256=sha256_file(cooker),
            status=cook["status"],
            published=cook["published"],
            active=cook["active"],
            updated=cook["updated"],
            notes=cook["notes"],
        )
    atomic_write_json(report / "verification.json", outcome)
    return outcome


def manufacturing(b, job, out, materials, viewer):
    city = out / "construction"
    bundle = out / "package"
    proof = out / "checks"
    walk = b["coverage"] == "walk"
    command = [
        ROOT / "thrum.py",
        "street",
        out / "fit/layout.json",
        out / "fit/style.json",
    ]
    opts = ["--cache", job / "cache/lots"]
    if walk:
        opts += ["--full", b["id"]]
    if materials:
        opts += ["--materials", materials]
    offline(
        out / "build.log",
        *command,
        city,
        *opts,
        "--tiers",
        "--check",
        "--no-road",
        *(["--viewer"] if viewer and not walk else []),
    )
    row = read(city / "street.json")
    path = city / row["lots"][0]["path"]
    shells = city / "exteriors" if walk else city
    shell = shells / read(shells / "street.json")["lots"][0]["path"]
    for folder, dst in [(path, bundle)] + (
        [(shell, bundle / "exterior")] if walk else []
    ):
        for name in ("building.json", "building.glb", "master.blend"):
            copy(folder / name, dst / name)
    for name in ("far.json", "far.glb"):
        copy(shells / name, bundle / "distant" / name)
    if materials:
        for name in ("ready.json", "sources.json", "bindings.json", "textile.json"):
            if (materials / name).is_file():
                copy(materials / name, bundle / "materials" / name)
    if walk:
        # Prove runtime routes against the same asset with its street apron attached.
        entrance = out / "visit"
        offline(out / "visit.log", *command, entrance, *opts)
        on_street = read(entrance / "street.json")["lots"][0]
        if on_street["glb_sha256"] != row["lots"][0]["glb_sha256"]:
            raise ValueError("Preview does not use the packaged building")
        offline(
            out / "walk.log",
            "-m",
            CITY + ".walk",
            entrance,
            entrance / "walk",
            *(() if viewer else ("--check-only",)),
        )
        copy(entrance / "walk/walk-check.json", proof / "walk.json")
        copy(city / "checks" / b["id"] / "audit.json", proof / "access.json")
        copy(city / "checks" / b["id"] / "promotion/locks.json", proof / "locks.json")
    copy(city / "checks/windows.json", proof / "windows.json")
    engine.emit(bundle, bundle / "thrum")
    return (
        "visit/walk/walk.html"
        if viewer and walk
        else "construction/inspect.html"
        if viewer
        else None
    )


def current(b, job):
    snapshot = read(job / "asset.json")
    key = snapshot["build"]
    if (
        not isinstance(key, str)
        or len(key) != 20
        or not all(i in "0123456789abcdef" for i in key)
    ):
        raise ValueError("Invalid asset key")
    folder = job / "builds" / key
    if sha256_file(folder / "manifest.json") != snapshot["manifest"]:
        raise ValueError("Changed package manifest")
    manifest = read(folder / "manifest.json")
    if manifest["brief"] != b or manifest["references"] != source_bank(b, job):
        raise ValueError("Brief or references no longer match the assembled asset")
    if manifest["files"] != local_files(folder / "package"):
        raise ValueError("Package changed. Preserve artist edits in a new revision.")
    return folder


def build(b, opt, job):
    start = perf_counter()
    bank = source_bank(b, job)
    layout, art, evidence = fit(b, job, opt.corrections)
    materials = configure(opt.materials, job, b, opt.bindings_depth)
    source = dict(
        brief=b,
        references=bank,
        layout=layout,
        art=art,
        fit=evidence,
        methods=signature(),
        materials=sha256_file(materials / "ready.json") if materials else None,
        coverage=b["coverage"],
        preview=opt.viewer,
        toolchain=street.code_digest("full"),
    )
    key = digest(source)[:20]
    folder = job / "builds" / key
    path = folder / "manifest.json"
    reuse = path.exists()
    if not reuse:
        for f in ("layout.json", "style.json", "evidence.json", "openings.png"):
            copy(job / "fit" / f, folder / "fit" / f)
        preview = manufacturing(b, job, folder, materials, opt.viewer)
        data = dict(
            **source,
            viewer=preview,
            files=local_files(folder / "package"),
            stage="candidate",
            review="Human design and visual review pending. Generated evidence is private. No open release granted.",
            seconds_before_reimport=round(perf_counter() - start, 3),
        )
        atomic_write_json(path, data)
    record = read(path)
    if digest({name: record[name] for name in source})[:20] != key:
        raise ValueError("Cached manifest no longer matches request")
    if record["files"] != local_files(folder / "package"):
        raise ValueError(
            "Edited or incomplete build. Preserve it and create a fresh job."
        )
    if record["viewer"] and not (folder / record["viewer"]).is_file():
        raise ValueError("Missing cached viewer")
    check = folder / "checks" / "verification.json"
    if not check.is_file() or opt.cooker:
        verify(folder, opt.cooker, godot=check.is_file() and read(check)["godot"])
    result = dict(
        asset=b["id"],
        build=key,
        manifest=sha256_file(path),
        package=f"builds/{key}/package",
        viewer=f"builds/{key}/" + record["viewer"] if record["viewer"] else None,
    )
    atomic_write_json(job / "asset.json", result)
    return dict(
        **result,
        reused=reuse,
        seconds=round(perf_counter() - start, 3),
        review=evidence["review"],
    )


def run(b, opt):
    job = opt.directory.resolve()
    if opt.action == "fit":
        return fit(b, job, opt.corrections)[2]
    if opt.action == "build":
        return build(b, opt, job)
    folder = current(b, job)
    if opt.action == "verify":
        return verify(folder, opt.cooker)
    if opt.action == "game":
        from .game import make

        make(opt.sdk, folder / "package/thrum", opt.output)
        return dict(game=str(opt.output.resolve()), checked=True)
    raise ValueError("Unknown asset action")
