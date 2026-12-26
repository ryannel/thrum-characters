"""Single low-resolution prompt and silhouette validation. Explicit actions only."""

import os
import re
import sys
import krea_pod as pod
from krea_spend import BASE, ledger, BUDGET, DISK

ROOT = BASE / "raw-turn"
MINUTES = 65
RATE = 0.59
LIMIT = 145
session = pod.session


def account(closed=False):
    first = ledger(BASE, require_closed=True)
    if len(first["leases"]) != 4:
        raise ValueError("Check prior receipts")
    if (ROOT / "lease" / "pod.json").exists():
        active = ledger(ROOT, require_closed=closed)
        if (
            len(active["leases"]) != 1
            or active["leases"][0]["started"] < first["leases"][-1]["through"]
        ):
            raise ValueError("Check session")
        extra = active["throughCurrentStopsUSD"]
        used = active["estimatedUSD"]
    else:
        if closed or (ROOT / "lease" / "requested.json").exists():
            raise ValueError("Locate prior request")
        extra = MINUTES * (RATE + DISK) / 60
        used = 0
    total = extra + first["estimatedUSD"]
    if total > BUDGET:
        raise ValueError("Check lifetime budget")
    return dict(
        estimatedUSD=round(used + first["estimatedUSD"], 5),
        throughStopUSD=round(total, 5),
        budgetUSD=BUDGET,
    )


def roster(root=ROOT):
    data = {}
    for filename, count in (("draft.json", 49), ("runs.json", 80), ("focus.json", 16)):
        path = root / filename
        if not path.exists():
            continue
        rows = session.read(path)
        if (
            len(rows) > count
            or data.keys() & rows.keys()
            or filename != "focus.json"
            and len(rows) != count
        ):
            raise ValueError("Check run roster")
        data.update(rows)
    if not 49 <= len(data) <= LIMIT:
        raise ValueError("Trial plan incomplete")
    return data


def verify_plans(names, root=ROOT):
    planned = roster(root)
    if not names or len(set(names)) != len(names) or not set(names) <= planned.keys():
        raise ValueError("Choose only recorded tests")
    for n in names:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", n):
            raise ValueError(n)
        p = root / (n + ".json")
        if pod.digest(p) != planned[n]["graph"]:
            raise ValueError("Changed " + n)
        g = session.read(p)
        if g["base"]["inputs"]["unet_name"] != "krea2_turbo_fp8_scaled.safetensors":
            raise ValueError("Stock Turbo only")
        if g["save"]["inputs"]["filename_prefix"] != n:
            raise ValueError("Check name")
        inputs = {}
        for node in g.values():
            if node["class_type"] in ("LoadImage", "LoadImageMask"):
                image = node["inputs"]["image"]
                if not re.fullmatch(r"studyseed[a-z0-9]+\.png", image):
                    raise ValueError("Check input")
                inputs[image] = pod.digest(root / "inputs" / image)
            if (
                "lora_name" in node["inputs"]
                and node["inputs"]["lora_name"] != "krea2_anygles_rank32.safetensors"
            ):
                raise ValueError("Unexpected adapter")
        if inputs != planned[n]["inputs"]:
            raise ValueError("Unrecognised input")
        if n in {"draft", "runs", "settings", "focus"}:
            raise ValueError("Reserved file")
        if not inputs and (
            g["latent"]
            != {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": 768, "height": 960, "batch_size": 1},
            }
            or g["sampler"]["inputs"]["model"] != ["base", 0]
        ):
            raise ValueError("Check raw trial")
    return planned


def configure():
    pod.HOME = ROOT
    session.ROOT = pod.LEASE = ROOT / "lease"
    pod.CAMERA = True
    pod.VALIDATION = False
    session.MAX_MINUTES = MINUTES
    session.GPU, session.DC, session.LIMIT = "NVIDIA A40", "CA-MTL-1", RATE


def main(action, *names):
    if action in ("budget", "closed", "check"):
        print(account(closed=action == "closed"))
        if action == "check":
            items = roster()
            verify_plans(list(items))
            print("Checked", len(items), "separate low-resolution graphs")
        return
    if os.environ.get("THRUM_OFFLINE") == "1":
        raise RuntimeError("Only check and budget actions work offline")
    if action not in (
        "quote",
        "create",
        "recover",
        "status",
        "logs",
        "setup",
        "submit",
        "fetch",
        "terminate",
    ):
        raise ValueError("One hard stop. No renewal.")
    configure()
    if action in ("create", "quote", "setup", "submit"):
        print(account(), flush=True)
    if action in ("create", "quote"):
        verify_plans(list(roster()))
        if (ROOT / "lease" / "requested.json").exists() or any(ROOT.glob("*.sent")):
            raise ValueError("Check prior requests before proceeding")
    if action == "quote":
        print(session.GPU, session.DC, session.quote())
        return
    if action == "submit":
        verify_plans(names)
        pod.check_batch(ROOT, names, LIMIT)
    if action == "fetch":
        if not names or not all((ROOT / (n + ".sent")).exists() for n in names):
            raise ValueError("Missing request")
    return pod.main(action, *names)


if __name__ == "__main__":
    main(*sys.argv[1:])
