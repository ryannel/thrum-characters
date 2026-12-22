"""Notebook controller. Local actions cannot rent, upload, run inference or extend a pod."""
import argparse
import base64
import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess as sp
import sys

from PIL import Image

import h3_drive_plan as d
import h3_drive_pod as pods

LOCAL = {"open", "guide", "prepare", "review", "select", "export", "replay", "restore", "add", "hollow"}
LABELS = {"signed.png": "Approved sheet", "panel.png": "Approved front", "detail.png": "Native crop",
          "pose.png": "Pose + camera", "front.png": "Selected covered front",
          "local.png": "Local Orla face"}


def thumb(path, label, width=290, height=235):
    with Image.open(path) as picture:
        old = picture.size
        picture.thumbnail((width, height), Image.Resampling.LANCZOS)
        data = io.BytesIO()
        picture.convert("RGB").save(data, format="JPEG", quality=91)
    return dict(preview=base64.b64encode(data.getvalue()).decode(), label=label, size=list(old))


def list_takes():
    shots = []
    for path in sorted((d.HOME / "takes").glob("*/plan.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        name = path.parent.name
        if not d.JOB.fullmatch(name):
            continue
        entry = d.read(path)
        if entry.get("schema") != d.SCHEMA or entry.get("options", {}).get("source") not in d.SOURCES:
            continue
        view = entry["study"]["view"]
        fields = ["fields.json", "measure.json", "receipt.json", "render.json", "plan.json"]
        step = next(i for i, f in enumerate(fields) if (path.parent / f).exists())
        shots.append(dict(job=name, view=view, label=d.LABEL[view], resolution=entry["options"]["resolution"], step=step))
    return shots


def state(*, live=False):
    local_refs = {role: sorted(p.stem for p in (d.HOME / "references" / role).glob("*.png")
                               if d.KEY.fullmatch(p.stem)) for role in ("face", "pose")}
    return dict(pod=pods.snapshot(live=live), takes=list_takes(), kept={k: v["job"] for k, v in d.selections().items()},
                references=local_refs,
                sets=[p.stem for p in sorted((d.HOME / "sets").glob("*.json"), key=lambda p:p.stat().st_mtime, reverse=True)])


def opening():
    from h3_drive_review import EXAMPLES
    poses = [dict(id=k, label=d.LABEL[k], angle=list(a), optional=k not in d.VIEWS) for k, a in d.CAMERAS.items()]
    saved = {k:v for k,v in EXAMPLES.items() if (d.HOME.parent / "realism" / k / "receipt.json").is_file()}
    return dict(views=poses, sources=d.SOURCES, sizes=d.SIZES, defaults=d.options(), examples=saved,
                models={k:v["repo"] for k,v in d.read(d.h3.HERE/"h3-turn-models.json").items()
                        if k in {"normal","pose","pointmap"}})


def preview(plan):
    from h3_drive_review import bank
    root = d.folder(plan["job"])
    cache = bank.Cache(bank.BANK, False)
    pics = []
    for i, key in enumerate(plan["study"]["guides"], 1):
        path = root / "inputs" / key
        picture = thumb(path, f"{i} · " + LABELS[key], 850, 440)
        name = cache.blob(path.read_bytes(), "png")
        if name != plan["inputs"][key] + ".png":
            raise ValueError("Reference changed while preparing the preview")
        picture["url"] = "http://127.0.0.1:5204/references/data/" + name
        pics.append(picture)
    return dict(plan=plan, images=pics)


def review(job):
    import h3_drive_review as inspector
    report = inspector.publish([job])
    if not report["example"]:
        report["timings"] = {phase:d.read(path) for phase in ("render", "measure")
                             if (path := d.folder(job) / (phase + "-timing.json")).is_file()}
    images = [thumb(inspector.BANK / report["images"][k], label, 235, 315)
              for k, label in (("colour", "Colour"), ("depth", "Relative depth"), ("normal", "Normals"))
              if k in report["images"]]
    return dict(review=report, images=images)


def local(action, params):
    if action == "open":
        return opening()
    if action == "add":
        digest = d.add_reference(**params)
        role = params["role"]
        return dict(role=role, reference=digest, images=[thumb(d.reference(role, digest), "Local Orla " + role)],
                    message="Saved only on this computer. Prepare inputs to review the new picture in place.")
    if action == "guide":
        view = params["view"]
        return dict(images=[thumb(d.pose(view, params.get("pose_ref", "")), d.LABEL[view])],
                    angle=d.CAMERAS[view], description=d.ANGLES[view])
    if action == "prepare":
        return preview(d.prepare(**params))
    if action == "restore":
        return preview(d.signed_plan(params["job"]))
    if action == "review":
        return review(params["job"])
    if action == "hollow":
        from h3_drive_front import build
        return build(params["job"])
    import h3_drive_review as inspector
    if action == "export":
        return inspector.export()
    if action == "replay":
        if not isinstance(params["key"], str) or not d.KEY.fullmatch(params["key"]):
            raise ValueError("Invalid snapshot")
        links = inspector.replay(d.HOME / "sets" / (params["key"] + ".json"))
        return dict(links=links, message="Rebuilt and verified from local originals.")
    if action == "select":
        return inspector.select(**params)
    raise ValueError("Unknown notebook action")


def dispatch(action, params):
    if action in LOCAL:
        os.environ["THRUM_OFFLINE"] = "1"
        return local(action, params)
    if action not in pods.ONLINE:
        raise ValueError("Unknown action")
    return pods.run(action, **params)


def describe_error(error):
    # No provider bodies, server log lines, environment variables, subprocess
    # arguments, SSH details or bearer credentials in the notebook's output.
    if isinstance(error, BlockingIOError):
        return "Another notebook operation is in progress. Refresh when it finishes."
    if isinstance(error, (sp.SubprocessError, TimeoutError)):
        return "Transport failed. Check status and progress before doing anything else. No automatic retry."
    if isinstance(error, FileNotFoundError):
        return "Private file missing. Restore " + Path(error.filename or "the required asset").name + " and try again."
    if isinstance(error, StopIteration):
        return "Add RUNPOD_API_KEY to the local project .env before requesting provider actions."
    if isinstance(error, (RuntimeError, ValueError, FileExistsError)) and not str(error).startswith("RunPod "):
        return str(error)[:350]
    return "Could not verify this action. Check the local receipts and provider status. No retry."


def process(action, params):
    d.HOME.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (d.HOME / "operation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if action == "live":
                if os.getenv("THRUM_OFFLINE"):
                    raise ValueError("Offline preview. Reload saved receipts to see recent pod activity.")
                return dict(ok=True, **state(live=True))
            result = dict(ok=True, **dispatch(action, params))
        except Exception as err:
            result = dict(ok=False, message=describe_error(err))
        return dict(result, **state())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", help="Verify one saved set by hash, offline")
    cli.add_argument("--request", action="store_true", help="One explicit notebook JSON request via stdin")
    args = cli.parse_args()
    os.umask(0o077)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            if args.replay:
                data = process("replay", dict(key=args.replay))
            elif args.request:
                request = json.load(sys.stdin)
                data = process(request["action"], request.get("params", {}))
            else:
                data = process("open", {})
        except Exception as err:
            data = dict(ok=False, message=describe_error(err))
    print(json.dumps(data, allow_nan=False))
    if not data["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
