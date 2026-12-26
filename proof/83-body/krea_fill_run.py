"""Short calibration on a single bounded worker. Never rent during offline replay."""

import os
import subprocess
import sys

from krea_rawpod import session, pod, RATE
from krea_latent_run import account as prior, ROOT as PREV
from krea_spend import ledger, DISK, BUDGET

ROOT = PREV.parent / "fill"
MAX = 30
LIMIT = 77


def account(closed=False):
    first = prior(closed=True)["estimatedUSD"]
    lease = ROOT / "lease"
    if (lease / "pod.json").exists():
        data = ledger(ROOT, require_closed=closed)
        if (
            len(data["leases"]) != 1
            or data["leases"][0]["started"]
            < ledger(PREV, require_closed=True)["leases"][-1]["through"]
        ):
            raise ValueError("Check prior receipts")
        reserved = data["throughCurrentStopsUSD"]
        used = data["estimatedUSD"]
    elif closed or (lease / "requested.json").exists():
        raise ValueError("Resolve the placement")
    else:
        reserved = (RATE + DISK) * MAX / 60
        used = 0
    if first + reserved > min(BUDGET, 4.13):
        raise ValueError("Check budget")
    return dict(
        estimatedUSD=round(first + used, 5),
        throughStopUSD=round(first + reserved, 5),
        budgetUSD=BUDGET,
    )


def check():
    from krea_fill_plan import COUNTS, plan

    full = {
        k: v
        for batch in COUNTS
        if batch != "turns" or (ROOT / "chosen.json").exists()
        for k, v in plan(batch).items()
    }
    if len(full) not in (LIMIT - 20, LIMIT):
        raise ValueError("Unexpected count")
    return full


def main(action, *names):
    if action in ("budget", "check", "closed"):
        print(account(closed=action == "closed"))
        if action == "check":
            print(len(check()), "verified graphs")
        return
    if os.environ.get("THRUM_OFFLINE") == "1" or action not in (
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
        raise ValueError("No online replay or renewal")
    pod.HOME = ROOT
    session.ROOT = pod.LEASE = ROOT / "lease"
    pod.CAMERA, pod.VALIDATION = True, False
    session.MAX_MINUTES = MAX
    session.GPU, session.DC, session.LIMIT = "NVIDIA A40", "CA-MTL-1", RATE
    if action in ("quote", "create", "setup", "submit"):
        print(account(), flush=True)
        # Pose imports force offline mode. Keep the replay there and only
        # pass names from its verified manifests to the live controller.
        subprocess.run(
            [sys.executable, __file__, "check"],
            check=True,
            env=dict(os.environ, THRUM_OFFLINE="1"),
        )
        record = {
            n: row
            for batch in ("looks", "pilots", "turns")
            if batch != "turns" or (ROOT / "chosen.json").exists()
            for n, row in session.read(ROOT / (batch + ".json")).items()
        }
    if action in ("create", "quote") and (
        (session.ROOT / "requested.json").exists() or any(ROOT.glob("*.sent"))
    ):
        raise ValueError("Check prior rental")
    if action == "quote":
        print(session.GPU, session.DC, session.quote())
        return
    if action == "submit":
        if not names or not set(names) <= record.keys():
            raise ValueError("Unplanned")
        for n in names:
            row = record[n]
            if pod.digest(ROOT / (n + ".json")) != row["graph"] or any(
                pod.digest(ROOT / "inputs" / image) != sha
                for image, sha in row["inputs"].items()
            ):
                raise ValueError("Changed inputs")
        pod.check_batch(ROOT, names, LIMIT)
    if action == "fetch":
        if not names or not set(names) <= {p.stem for p in ROOT.glob("*.sent")}:
            raise ValueError("Not submitted")
    return pod.main(action, *names)


if __name__ == "__main__":
    main(*sys.argv[1:])
