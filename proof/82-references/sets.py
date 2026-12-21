"""Plan, evaluate, approve or replay immutable character references offline."""

import os

os.environ["THRUM_OFFLINE"] = "1"
import argparse
import json
import resource
import sys
import time
from pathlib import Path
import numpy as np
from bank import BANK, REVIEW, LOCK, read, sources, filehash, publish, updating
from measure import HERE, ROOT
from sculpt.store import key, Cache, encode
from recipe import (
    SLOTS,
    VERSION,
    BODY,
    MAPS,
    PLANE,
    DETAIL,
    OPTIONAL,
    BUDGET,
    DEVELOPMENT,
    TEST,
)
from texture import sheet, sample, compare
from likeness import contrast, ANGLES, face_data
from parts import inspect
from reference_views import load, check_heads, meta, decode
from refits import compare as refits, record, HOME

CAPTURES = HERE / "captures.json"
APPROVALS = HERE / "approvals.json"
RULES = {
    "minMapIoU": 0.95,
    "minSides": 0.8,
    "minFrontRear": 0.76,
    "maxHeightSpread": 0.06,
    "minFrontStructure": 0.49,
    "minObliqueStructure": 0.32,
    "minMouthPixels": 70,
}
VERSION_CHECK = "evaluation-1"


def reviewed():
    return read(APPROVALS) if APPROVALS.is_file() else {}


def inputs(name):
    cap = read(CAPTURES).get(name)
    if not cap:
        raise ValueError(f"{name}: no registered capture. See intake.py.")
    if (
        cap["version"] != VERSION
        or cap["name"] != name
        or set(cap["slots"]) != set(SLOTS)
    ):
        raise ValueError(f"{name}: wrong capture recipe")
    roles = cap["roles"]
    if roles not in (["head", BODY, MAPS, DETAIL], ["head", BODY, PLANE, DETAIL]):
        raise ValueError("Unexpected group composition")
    records = read(LOCK)[name]
    chosen = {role: records[role] for role in roles}
    check_bundle(cap, chosen)
    return cap, chosen


def check_bundle(cap, chosen):
    head, body, maps, detail = cap["roles"]
    fields = chosen[maps]
    root = chosen[head]["files"]["colour"]
    if any(key(spec) != cap["registry"][k] for k, spec in chosen.items()):
        raise ValueError("Differing registered evidence")
    if len({s["height"] for s in chosen.values()}) != 1:
        raise ValueError("Inconsistent scale assumptions")
    if {k: v["file"] for k, v in cap["head"].items()} != chosen[head]["files"]:
        raise ValueError("Head evidence changed")
    if chosen[body]["parent"] != root or any(
        chosen[r]["parent"] != chosen[body]["files"]["colour"] for r in (maps, detail)
    ):
        raise ValueError("Wrong guide or full-body reference")
    for role, src in SLOTS.items():
        slot = cap["slots"][role]
        parent = root if src == head else cap["slots"][src]["response"]
        if not parent or slot["parent"] != parent or not slot["conditioning"]:
            raise ValueError("Wrong conditioning source for " + role)
        if role == OPTIONAL and maps == PLANE:
            if not fields.get("normalSource") or not cap["reason"]:
                raise ValueError("Undeclared derived normal")
            continue
        if slot["status"] != "ready":
            raise ValueError("Missing " + role)
        group, kind = (
            (role, "colour") if role in (body, detail) else role.rsplit("-", 1)
        )
        if slot["response"] != chosen[maps if group == MAPS else group]["files"][kind]:
            raise ValueError("Wrong response for " + role)


def required(name, chosen):
    for group, spec in chosen.items():
        for channel, digest in spec["files"].items():
            if group in (MAPS, PLANE) and (
                channel == "colour" or (group == PLANE and channel == "normal")
            ):
                continue
            yield sources(name, group)[channel], digest
    yield (
        ROOT / ".cache/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    )


def preflight(name, chosen):
    issues = []
    files = []
    for path, digest in required(name, chosen):
        if not path.is_file():
            issues.append("Missing " + str(path))
        elif filehash(path) != digest:
            issues.append("Changed " + str(path))
        else:
            files.append(str(path.relative_to(ROOT)))
    return files, issues


def block_reasons(d):
    reasons = []
    for group, s in d["maps"].items():
        if s["minIoU"] < RULES["minMapIoU"]:
            reasons.append(group + " map registration")
        if "unknown" in s["axes"].values():
            reasons.append(group + " normal convention")
    if d["body"]["spread"] > RULES["maxHeightSpread"]:
        reasons.append("Height disagreement")
    if (
        d["body"]["sides"] < RULES["minSides"]
        or d["body"]["facing"] < RULES["minFrontRear"]
    ):
        reasons.append("Outline disagreement")
    if d["body"]["minMargin"] <= 0:
        reasons.append("Clipped body")
    if d["mouth"] < RULES["minMouthPixels"]:
        reasons.append("Low face sampling")
    for k, value in d["faces"].items():
        if (
            value is None
            or value
            < RULES["minFrontStructure" if k == "Front" else "minObliqueStructure"]
        ):
            reasons.append(k + " face needs review")
    return reasons


def metrics(name, cap, rows):
    head, body, fields, parts = [rows[r] for r in cap["roles"]]
    h = check_heads(head)
    references = {name: {k: face_data(head, k) for k in ANGLES}}
    faces = contrast(body, references)
    face = body["frames"]["Front"]["face"]
    if not face or not head["frames"]["Front"]["face"]:
        raise ValueError("Missing head or body landmarks")
    result = dict(
        body=dict(
            **body["stats"],
            minMargin=min(f["margin"] for f in body["frames"].values()),
            warm=round(float(np.mean([f["skin"] for f in body["frames"].values()])), 4),
        ),
        faces={k: m[name]["structure"] for k, m in faces.items()},
        mouth=face["mouth"],
        cheeks=compare(sample(head), sample(body)),
        parts=inspect(body, parts, body["inputs"]["height"]),
        maps={},
    )
    for k, values, axes in [
        ("head", h["metrics"], h["axes"]),
        ("body", fields["frames"], fields["inputs"]["axes"]),
        ("detail", parts["frames"], parts["inputs"]["axes"]),
    ]:
        result["maps"][k] = dict(
            axes=axes,
            minIoU=min(
                f[c + "IoU"] for f in values.values() for c in ["normal", "depth"]
            ),
            views={
                angle: [f["depthIoU"], f["normalIoU"]] for angle, f in values.items()
            },
        )
    return result


def view_record(link):
    r = record(link)
    for f in [r["glb"]] + [
        im for frame in r["frames"] for im in frame["images"].values()
    ]:
        p = HOME / "review" / f
        if filehash(p) != p.stem:
            raise ValueError("Missing or corrupt " + str(p))
    return r


def rough_results(name, role):
    # Reuse the exact saved solver and exported meshes between reports.
    trials = refits(name, role, [4, "rear6", 8])
    variants = {}
    for tag in ["4-both", "rear6-both", "rear6-fit", "8-both", "8-fit"]:
        t = trials[tag]
        arm = t["probes"]["Front"]
        checks = [t["scores"][a] for a in ("L 45", "R 45") if a not in t["used"]]
        variants[tag] = dict(
            key=t["key"],
            glb=record(t["key"])["glb"],
            components=t["components"],
            inputLeftMAEmm=t["probes"]["Left"]["frontMAEmm"],
            missingOuter=round(arm["missed"] / max(arm["total"], 1), 4),
            extraOuter=round(arm["outside"] / max(arm["total"], 1), 4),
            unusedFront=np.mean(checks, axis=0).round(5).tolist() if checks else None,
        )
    cameras = {
        f["name"]: {
            k: f[k] for k in ("angle", "shape", "camera", "bias", "search") if k in f
        }
        for f in record(trials["8-fit"]["original"])["frames"]
    }
    return dict(models=variants, cameras=cameras)


def cost(cap):
    slots = cap["slots"]
    return dict(
        requests=len(slots),
        images=sum(s["status"] == "ready" for s in slots.values()),
        forecast=sum(BUDGET.values()),
        retries=0,
        unpriced=sum(s["usd"] is None for s in slots.values()),
        seconds=round(sum(s["seconds"] for s in slots.values()), 3),
        usd=round(sum(s["usd"] or 0 for s in slots.values()), 6),
    )


def material_evidence(cache, body):
    """The exported full-size colour selector and viewer use the same binary mask."""
    from reference_views import mask, material_masks
    from texture import rgb
    from bank import image

    result = {}
    for angle, frame in body["frames"].items():
        colour = rgb(frame)
        m = mask(frame)
        _, _, use = material_masks(colour, m, frame["box"])
        result[angle] = dict(
            mask=image(cache, use.astype("uint8") * 255),
            portion=round(float(use.sum() / m.sum()), 5),
        )
    return result


def evaluate(name, cap, selection):
    start = time.monotonic()
    publish([name], only=cap["roles"])
    rows, keys = {}, {}
    for role in cap["roles"]:
        rows[role], keys[role] = sheet(name, role)
    cache = Cache(BANK, False)

    def stage(task, dependencies, fn):
        _, data = cache.stage(task, dependencies, lambda out: fn())
        return data

    stats = stage(
        "evidence",
        [
            key(cap),
            keys,
            VERSION_CHECK,
            [
                filehash(HERE / f)
                for f in [
                    "reference_views.py",
                    "parts.py",
                    "likeness.py",
                    "texture.py",
                    "sets.py",
                ]
            ],
        ],
        lambda: metrics(name, cap, rows),
    )
    field = cap["roles"][2]
    models = stage(
        "rough checks",
        [
            keys[field],
            VERSION_CHECK,
            [filehash(HERE / f) for f in ["rough.py", "refits.py"]],
        ],
        lambda: rough_results(name, field),
    )

    def validate():
        for model in models["models"].values():
            r = view_record(model["key"])
            if (
                r["glb"] != model["glb"]
                or not (HOME / "review/catalog" / (model["key"] + ".json")).is_file()
            ):
                raise ValueError("Missing rough export")

    try:
        validate()
    except (ValueError, OSError):
        restored = rough_results(name, field)
        if restored != models:
            raise ValueError("Saved rough builds differ")
        validate()
    views = {}
    for group, role in [("head", "head"), ("body", field), ("detail", DETAIL)]:
        row = rows[role]
        views[group] = [
            meta(row, a, group, cap, models["cameras"], stats["maps"][group]["axes"])
            for a in row["views"]
        ]
    transfer = stage(
        "colour selector",
        [keys[BODY], filehash(HERE / "reference_views.py"), VERSION_CHECK],
        lambda: material_evidence(cache, rows[BODY]),
    )
    if any(
        not (REVIEW / r["mask"]).is_file()
        or filehash(REVIEW / r["mask"]) != Path(r["mask"]).stem
        for r in transfer.values()
    ):
        if material_evidence(cache, rows[BODY]) != transfer:
            raise ValueError("Changed material selector")
    summary = dict(
        name=name,
        version=VERSION,
        evaluation=VERSION_CHECK,
        evidence=key(cap),
        cost=cost(cap),
        roles=cap["roles"],
        transfer=transfer,
        keys=keys,
        metrics=stats,
        rough=models,
        views=views,
        limitations=cap["reason"],
        height=selection[field]["height"],
        criteria=RULES,
        reasons=block_reasons(stats),
        bodyNormal=selection[field].get("normalSource", "colour prediction"),
        assumptions="Private fictional adult design. Nominal height in metres. Relative predictions. No guarantee of hidden colour, body shape or pores.",
    )
    code = cache.blob(encode(summary), "json").split(".")[0]
    return (
        summary,
        code,
        dict(seconds=round(time.monotonic() - start, 3), cache=cache.trace),
    )


def attach(summary, stamp, decision=None):
    wrapper = dict(name=summary["name"], report=stamp, review=decision)
    cache = Cache(BANK, False)
    if decision:
        # A cold replay must also restore the link shared before visual approval.
        cache.blob(encode(dict(wrapper, review=None)), "json")
    pointer = cache.blob(encode(wrapper), "json").split(".")[0]
    f = REVIEW / "catalog.json"
    with updating(f) as catalog:
        for role, code in summary["keys"].items():
            row = catalog[summary["name"]][role]
            if row["key"] != code:
                raise ValueError("Stale study registry")
            row["review"] = pointer
    return pointer


def run(name, action="replay", pin=None, decision=None):
    start = time.monotonic()
    cap, selection = inputs(name)
    approved = reviewed().get(name)
    files, issues = preflight(name, selection)
    result = dict(
        name=name,
        version=VERSION,
        providerRequests=0,
        retries=0,
        reviewCalls=0,
        requiredFiles=files,
        issues=issues,
        approved=bool(approved),
        sources=key(cap),
    )
    if approved and approved["sources"] != key(cap):
        issues.append("Changed approved capture")
    if action == "plan":
        return result
    if action == "replay" and not approved:
        issues.append("No approved record for " + name)
    if issues:
        return result
    summary, stamp, timing = evaluate(name, cap, selection)
    if approved and approved["report"] != stamp:
        issues.append("Approval and replay evidence disagree")
        return result
    if action == "accept":
        if pin != stamp or not decision or not decision.strip():
            raise ValueError("Approval needs the evaluated digest and review findings")
        if summary["reasons"]:
            raise ValueError("Failed technical checks: " + str(summary["reasons"]))
        entry = dict(report=stamp, sources=key(cap), decision=decision.strip())
        if approved and approved != entry:
            raise ValueError("Preserve the original signed-off assessment")
        with updating(APPROVALS, pretty=True) as prior:
            if prior.get(name, entry) != entry:
                raise ValueError("Conflicting assessment")
            prior[name] = entry
        approved = entry
    link = attach(summary, stamp, approved)
    result.update(
        report=stamp,
        review=link,
        approved=bool(approved),
        flags=summary["reasons"],
        timing=timing,
        wallSeconds=round(time.monotonic() - start, 3),
        peakMiB=round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1048576 if sys.platform == "darwin" else 1024),
            1,
        ),
    )
    return result


def export(name, group, angle, out):
    approved = reviewed().get(name)
    cap, selection = inputs(name)
    if not approved or approved["sources"] != key(cap):
        raise ValueError("Missing or changed approval")
    summary = load(approved["report"])
    row = load(
        summary["keys"][
            {"head": "head", "body": cap["roles"][2], "detail": DETAIL}[group]
        ]
    )
    if row["inputs"] != selection[row["role"]] or angle not in row["views"]:
        raise ValueError("Missing or stale registration")
    arrays = decode(row, angle, summary["metrics"]["maps"][group]["axes"])
    if group == "body":
        original = load(summary["keys"][BODY])
        from texture import rgb

        arrays["nativeColour"] = rgb(original["frames"][angle])
        arrays["nativeColourCandidate"] = (
            rgb({"images": {"colour": summary["transfer"][angle]["mask"]}})[:, :, 0]
            > 128
        )
    with out.open("xb") as f:
        np.savez_compressed(f, **arrays, report=approved["report"], angle=angle)
    return dict(file=str(out), sha256=filehash(out), providerRequests=0, reviewCalls=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action", choices=["plan", "evaluate", "accept", "replay", "export"]
    )
    cli.add_argument("names", nargs="+", choices=DEVELOPMENT + TEST)
    cli.add_argument("--pin")
    cli.add_argument("--decision")
    cli.add_argument("--group", choices=["head", "body", "detail"])
    cli.add_argument("--view")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.action in ("accept", "export") and len(args.names) != 1:
        cli.error("Use one subject at a time for approval or export")
    if args.action == "export" and not (args.output and args.group and args.view):
        cli.error("Specify --group, --view and --output")
    failed = False
    for name in args.names:
        try:
            response = (
                export(name, args.group, args.view, args.output)
                if args.action == "export"
                else run(name, args.action, args.pin, args.decision)
            )
            failed |= bool(response.get("issues") or response.get("flags"))
        except (ValueError, RuntimeError, OSError, KeyError, SystemExit) as exc:
            response = dict(
                name=name, issues=[str(exc)], providerRequests=0, reviewCalls=0
            )
            failed = True
        print(json.dumps(response), flush=True)
    sys.exit(1 if failed else 0)
