"""Verify archived submissions against the exact recipe and register a candidate."""

import argparse
import json
from pathlib import Path
import sys
import generate
from recipe import VERSION, BODY, MAPS, OPTIONAL, PLANE, DETAIL, DEVELOPMENT, TEST
from bank import read, register, LOCK, atomic, key, filehash, sources, verify, publish

HERE = Path(__file__).resolve().parent
RECEIPTS = HERE / "captures.json"


def metadata(name):
    batch = generate.plan(name)
    if batch["remainingCalls"]:
        raise ValueError(
            f"{name}: incomplete capture, {batch['remainingCalls']} unattempted slots"
        )
    result = {}
    for role, info in batch["slots"].items():
        if info["state"] != "ready" and not (
            role == OPTIONAL and info["state"] == "failed" and info.get("http") == 400
        ):
            raise ValueError(f"{name}/{role}: {info['state']}")
        path = generate.slot(name, role)
        saved = read(path / "submission.json")
        result[role] = dict(
            status=info["state"],
            response=info.get("sha256"),
            model=saved["model"],
            parent=saved["parent"],
            conditioning=saved["input"],
            request=info["request"],
            prompt=generate.capture.digest(saved["prompt"].encode()),
            usd=info["usd"],
            seconds=info["seconds"],
            http=info["http"],
            config=saved["config"],
        )
    return result


def retain(name):
    records = metadata(name)
    # Pin all three pre-existing head sheets. They are sunk inputs to this phase.
    register(name, "head", True)
    register(name, BODY)
    reason = None
    maps = MAPS
    if records[OPTIONAL]["status"] == "ready":
        register(name, MAPS, True)
        axes = read(LOCK)[name][MAPS]["axes"]
        if "unknown" in axes.values():
            reason = "Unresolved body normal axes"
    else:
        reason = "Body normal request failed with HTTP 400"
    if reason:
        maps = PLANE
        register(name, PLANE, True)
    register(name, DETAIL, True)
    roles = ["head", BODY, maps, DETAIL]
    registry = read(LOCK)[name]
    for k in roles:
        verify(name, k, registry[k])
    head = {}
    for kind, p in sources(name, "head").items():
        data = read(p.with_suffix(".json"))
        head[kind] = dict(
            model=data.get("model"),
            file=filehash(p),
            prompt=generate.capture.digest(data["prompt"].encode())
            if "prompt" in data
            else None,
        )
    # Use only orientation from the earlier head review. The exact native
    # cut lines and offsets in that fitter differ from the uniform crops here.
    colour = sources(name, "head")["colour"]
    head["colour"]["process"] = read(colour.with_suffix(".json")).get("process")
    cameras = colour.parents[1] / "live/views.json"
    rotations = {}
    if cameras.is_file():
        for label, info in read(cameras).items():
            if info.get("sheet") == head["colour"]["file"] and info.get("native"):
                rotations[label] = info["R"]
    candidate = dict(
        version=VERSION,
        name=name,
        roles=roles,
        slots=records,
        head=head,
        rotations=rotations,
        reason=reason,
        registry={k: key(registry[k]) for k in roles},
    )
    prior = read(RECEIPTS) if RECEIPTS.is_file() else {}
    if name in prior and (
        prior[name]["slots"] != candidate["slots"]
        or prior[name]["registry"] != candidate["registry"]
    ):
        raise ValueError("A different first capture is already recorded")
    prior[name] = candidate
    atomic(RECEIPTS, (json.dumps(prior, indent=2, sort_keys=True) + "\n").encode())
    publish([name], only=roles)
    return candidate


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="+", choices=DEVELOPMENT + TEST)
    args = cli.parse_args()
    failures = []
    for name in args.names:
        try:
            candidate = retain(name)
            print(
                name,
                key(candidate),
                candidate["roles"],
                candidate["reason"] or "Direct predictions",
            )
        except (ValueError, OSError, RuntimeError) as err:
            failures.append(f"{name}: {err}")
    if failures:
        sys.exit("\n".join(failures))
