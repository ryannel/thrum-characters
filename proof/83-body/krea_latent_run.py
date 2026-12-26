"""Bounded text-only latent and pose pilot. All replay and planning stay local."""

import sys
import re
import os
import json
from krea_spend import ledger, BASE, BUDGET, DISK
from krea_rawpod import pod, session, account as prior, ROOT as PREV, RATE
from krea_pod import digest

LORA = "krea2_anygles_rank32.safetensors"
INITIAL = "0655c5ece4dbeea41cf54015578b751424883428a4d530619c50237ef4bb6c87"

ROOT = BASE / "trajectory"
MINUTES = 55
LIMITS = {
    "trials": 45,
    "detail": 32,
    "portrait": 36,
    "continuity": 16,
    "turn": 20,
    "wording": 16,
    "apertures": 24,
    "copper": 12,
    "copperturn": 20,
}
RAW = ("trials", "detail", "wording")


def account(closed=False):
    first = prior(closed=True)
    total = first["estimatedUSD"]
    used = 0
    reserve = (RATE + DISK) * MINUTES / 60
    if (ROOT / "lease" / "pod.json").exists():
        data = ledger(ROOT, require_closed=closed)
        if (
            len(data["leases"]) != 1
            or data["leases"][0]["started"]
            < ledger(PREV, require_closed=True)["leases"][-1]["through"]
        ):
            raise ValueError("Check prior and current leases")
        used = data["estimatedUSD"]
        reserve = data["throughCurrentStopsUSD"]
    elif closed or (ROOT / "lease" / "requested.json").exists():
        raise ValueError("Unresolved placement")
    if total + reserve > BUDGET:
        raise ValueError("Insufficient budget")
    return dict(
        estimatedUSD=round(total + used, 5),
        throughStopUSD=round(total + reserve, 5),
        budgetUSD=BUDGET,
    )


def freeze(key, groups):
    from krea_review import bank

    if key not in LIMITS:
        raise ValueError("Choose a study")
    ROOT.mkdir(exist_ok=True)
    index = {}
    for group, graphs in groups.items():
        for n, g in graphs.items():
            if n in index or not re.fullmatch(r"[a-z][a-z0-9_]*", n) or n in LIMITS:
                raise ValueError(n)
            g["save"]["inputs"]["filename_prefix"] = n
            data = (json.dumps(g, indent=2) + "\n").encode()
            path = ROOT / (n + ".json")
            if not path.exists():
                with path.open("xb") as f:
                    f.write(data)
            if path.read_bytes() != data:
                raise ValueError(n)
            index[n] = dict(group=group, graph=digest(path), inputs=inputs(g, key))
    if not 0 < len(index) <= LIMITS[key]:
        raise ValueError("Check count")
    dest = ROOT / (key + ".json")
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(bank.encode(index))
    if dest.read_bytes() != bank.encode(index):
        raise ValueError("Changed queue")
    print(" ".join(index))


def inputs(g, key):
    if (
        g["base"]["inputs"]["unet_name"] != "krea2_turbo_fp8_scaled.safetensors"
        or g["sampler"]["inputs"]["steps"] != 8
    ):
        raise ValueError("Stock Turbo at eight steps only")
    used = {}
    for item in g.values():
        d = item["inputs"]
        if "lora_name" in d and (key in RAW or d["lora_name"] != LORA):
            raise ValueError("Check adapter")
        if item["class_type"].startswith("LoadImage"):
            n = d["image"]
            if key in RAW or not re.fullmatch(r"studytrajectory[a-z0-9]+\.png", n):
                raise ValueError("Unexpected input")
            used[n] = digest(ROOT / "inputs" / n)
    if key in RAW and (
        g["latent"]
        != {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 768, "height": 960, "batch_size": 1},
        }
        or g["sampler"]["inputs"]["model"] != ["base", 0]
        or any(k["class_type"] in ("VAEEncode", "CLIPVisionEncode") for k in g.values())
    ):
        raise ValueError("Expected text and noise")
    return used


def check(*, recreate=False):
    # Keep offline review imports separate from the live controller.
    if recreate:
        from krea_latent import start

        from krea_latent_detail import follow, archive_wording
        from krea_ciara import a8_text

        original = {
            n: g
            for group in (
                start(),
                follow(),
                archive_wording(a8_text()) if (ROOT / "wording.json").exists() else {},
            )
            for graphs in group.values()
            for n, g in graphs.items()
        }
    roster = {}
    for key, count in LIMITS.items():
        path = ROOT / (key + ".json")
        if key != "trials" and not path.exists():
            continue
        records = session.read(path)
        if not 0 < len(records) <= count or set(records) & set(roster):
            raise ValueError("Check names")
        if key == "trials" and (digest(path) != INITIAL or len(records) != count):
            raise ValueError("Check all raw tests")
        for n, row in records.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]*", n):
                raise ValueError(n)
            p = ROOT / (n + ".json")
            g = session.read(p)
            if key in RAW and recreate:
                original[n]["save"]["inputs"]["filename_prefix"] = n
                if g != original[n]:
                    raise ValueError("Unexpected raw setting")
            if (
                g["save"]["inputs"]["filename_prefix"] != n
                or digest(p) != row["graph"]
                or inputs(g, key) != row["inputs"]
            ):
                raise ValueError("Changed plan " + n)
        roster.update(records)
    return roster


def main(action, *names):
    if action == "wording":
        from krea_latent_detail import archive_wording
        from krea_ciara import a8_text

        return freeze("wording", archive_wording(a8_text()))
    if action == "plan":
        from krea_latent import start

        return freeze("trials", start())
    if action == "check":
        print(len(check(recreate=True)), "graphs verified")
        return
    if action in ("closed", "budget"):
        print(account(closed=action == "closed"))
        return
    if os.environ.get("THRUM_OFFLINE") == "1":
        raise RuntimeError("Only offline plans or checks")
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
        raise ValueError("Single fixed stop")
    pod.HOME = ROOT
    session.ROOT = pod.LEASE = ROOT / "lease"
    pod.CAMERA = True
    pod.VALIDATION = False
    session.MAX_MINUTES = MINUTES
    session.GPU, session.DC, session.LIMIT = "NVIDIA A40", "CA-MTL-1", RATE
    if action in ("create", "quote", "setup", "submit"):
        print(account(), flush=True)
        record = check()
    if action in ("create", "quote") and (
        (ROOT / "lease" / "requested.json").exists() or any(ROOT.glob("*.sent"))
    ):
        raise ValueError("Check prior placement")
    if action == "quote":
        print(session.GPU, session.DC, session.quote())
        return
    if action == "submit":
        if not names or not set(names) <= record.keys():
            raise ValueError("Unplanned")
        pod.check_batch(ROOT, names, sum(LIMITS.values()))
    if action == "fetch" and (
        not names or not all((ROOT / (n + ".sent")).exists() for n in names)
    ):
        raise ValueError("Missing request")
    return pod.main(action, *names)


if __name__ == "__main__":
    main(*sys.argv[1:])
