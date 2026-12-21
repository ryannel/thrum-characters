"""Compile a full-figure technical turn. Planning uses no provider or model."""
import argparse
import json
import re
from pathlib import Path

from h3 import SIZE, EDIT_SEED, digest
from h3_block import VIEWS
from h3_brief import Appearance, brief

HERE = Path(__file__).resolve().parent
ORDER = ("front", "left45", "high", "right45", "left", "right", "rear", "left135", "right135", "low")


def validate(cast):
    """Keep camera targets separate from the character and the chosen attempt."""
    if not re.fullmatch(r"[a-z][a-z0-9]{0,15}", cast["id"]):
        raise ValueError("Check the character ID")
    if not 0 < cast["heightMetres"] < 4:
        raise ValueError("Supply the adult subject's design height in metres")
    order = cast.get("order", ORDER)
    if sorted(order) != sorted(VIEWS) or order[0] != "front":
        raise ValueError("Each camera once, starting with front")
    selection = cast.get("selection", {})
    if set(selection) - set(order) or len(set(selection.values())) != len(selection):
        raise ValueError("Unknown camera or duplicate source")
    for key in ("front", "rear", "profile"):
        if key != "front" and key not in cast:
            continue
        ref = cast[key]
        if (not re.fullmatch("[a-z][a-z0-9_]{0,40}", ref["job"])
                or not re.fullmatch("[a-f0-9]{64}", ref["sha256"])):
            raise ValueError("Specify a named and pinned image")
        if key != "profile" and selection.get(key, ref["job"]) != ref["job"]:
            raise ValueError("Selection replaces an anchor")
    return Appearance(**cast["appearance"])


def plan(cast, pins=None):
    """One direct source for likeness. A projection, if present, only guides the camera."""
    appearance = validate(cast)
    front = cast["front"]
    jobs = []
    for view in cast.get("order", ORDER):
        locked = cast.get(view) if view in ("front", "rear") else None
        if view=="right" and cast.get("profile") and cast.get("selection",{}).get(view)==cast["profile"]["job"]:
            locked = cast["profile"]
        job = (locked["job"] if locked else
               cast.get("selection", {}).get(view, f"shot_{cast['id']}_{view}"))
        if not re.fullmatch("[a-z][a-z0-9_]{0,40}", job):
            raise ValueError("Invalid job name")
        files = (pins or {}).get(job, {})
        if locked and pins is not None and files.get("image.png") != locked["sha256"]:
            raise ValueError("Wrong saved anchor " + view)
        row = dict(job=job, view=view, angle=list(VIEWS[view]), image=files.get("image.png"),
                   fields=files.get("fields.npz"), reuse=bool(locked))
        if not locked:
            guides = {front["job"] + ".png": front["sha256"]}
            control = cast.get("projections", {}).get(job)
            if control:
                if not re.fullmatch("[a-f0-9]{64}", control):
                    raise ValueError("Unpinned projection")
                guides[job + "_rays.png"] = control
            first = job in cast.get("cameraFirst",[])
            if first:
                guides=dict(reversed(list(guides.items())))
            row["inputs"] = guides
            row["spec"] = dict(prompt=brief(view, appearance=appearance, projection=bool(control), camera_first=first,
                                            frame=job in cast.get("framing",[])),
                               guides=list(guides), sampler="lcm", size=list(SIZE), view=view,
                               angle=row["angle"], source="direct", anchor=front["sha256"], seed=EDIT_SEED)
            if job.startswith("capture48_") and not job.startswith("capture48_clean_"):
                # Legacy photographs can enter a control set. Never attribute a
                # newer prompt to the older photographs, or order them again.
                from h3_turn import prescribed
                spec = json.loads(json.dumps(prescribed(job)))
                if spec["view"]!=view or spec["anchor"]!=front["sha256"] or spec["guides"]!=list(guides):
                    raise ValueError("Check original source and camera for "+job)
                row["spec"] = spec
        jobs.append(row)
    if len({r["job"] for r in jobs}) != len(ORDER):
        raise ValueError("A capture cannot represent two views")
    return jobs


def check_receipt(row, receipt):
    if (receipt["variant"] != row["job"] or receipt["study"]["view"] != row["view"]
            or receipt["study"]["angle"] != row["angle"] or receipt["size"] != list(SIZE)
            or (row["image"] and receipt["sha256"] != row["image"])):
        raise ValueError("Check view, camera, original and size")
    if not row["reuse"] and (receipt["study"] != row["spec"] or receipt["inputs"] != row["inputs"]
                              or receipt["seed"] != row["spec"]["seed"]):
        raise ValueError("Changed capture conditions")


def attempt(cast, job):
    """Reconstruct a named attempt without changing the selected camera list."""
    for row in plan(cast):
        if row["job"] == job:
            return row
    view = cast.get("attempts", {}).get(job)
    if view not in ORDER or view == "front" or not job.startswith(f"shot_{cast['id']}_{view}_"):
        raise ValueError("Unregistered job " + job)
    choices = dict(cast.get("selection", {}), **{view:job})
    row, = [r for r in plan(dict(cast, selection=choices)) if r["job"]==job]
    return row


def worker(row, folder):
    """Rebuild only a recipe already compiled by the controller. No chain of edits."""
    if row["reuse"]:
        raise ValueError("Reuse saved anchor")
    for name, sha in row["inputs"].items():
        if Path(name).name != name or digest(folder / name) != sha:
            raise ValueError("Wrong input " + name)
    return row["spec"]


def on_pod(subject, job, folder):
    """Use only the existing front and a digest-checked optional projection."""
    import shutil
    row = attempt(subject, job)
    front = subject["front"]
    src = HERE / front["job"] / "image.png"
    if digest(src) != front["sha256"]:
        raise ValueError("Restore the pinned front original")
    dst = folder / (front["job"]+".png")
    if not dst.exists():
        shutil.copyfile(src, dst)
    return worker(row, folder)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("subject", type=Path, nargs="?", default=HERE / "orla-orbit.json")
    cli.add_argument("--plan", action="store_true", required=True)
    focus = cli.add_mutually_exclusive_group()
    focus.add_argument("--view", choices=ORDER)
    focus.add_argument("--attempt",help="Review a named alternative without selecting it")
    args = cli.parse_args()
    cast = json.loads(args.subject.read_bytes())
    pins = json.loads((HERE / "h3-turns.json").read_bytes())["files"] if cast["id"] == "orla" else None
    if args.attempt:
        row = attempt(cast, args.attempt)
        files = (pins or {}).get(args.attempt,{})
        records = [dict(row,image=files.get("image.png"), fields=files.get("fields.npz"))]
    else:
        records = [r for r in plan(cast, pins) if args.view in (None, r["view"])]
    images = sum(not r["reuse"] and not r["image"] for r in records)
    maps = sum(not r["fields"] for r in records)
    print(json.dumps(dict(submitted=0, retries=0, images=images, maps=maps,
                          estimatedWarmSeconds=images*285+maps*25+
                          sum(15 for r in records if r["job"].startswith("shot_") and not r["fields"]),
                          jobs=records), indent=2))
