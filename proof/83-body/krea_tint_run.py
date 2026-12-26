"""Bounded text-only 5B revision. No implicit placement, retries or renewal."""

import os
import subprocess as sp
import sys
from krea_fill_run import account as previous, pod, session, RATE
from krea_spend import ledger, DISK, BUDGET
from krea_tint import ROOT, OLD, LIMIT, GROUPS, planned, read, digest

MAX = 30
LEASE = ROOT / "lease"


def cost(root, prior, first, ceiling, closed=False):
    lease = root / "lease"
    if (lease / "pod.json").exists():
        data = ledger(root, require_closed=closed)
        if (
            len(data["leases"]) != 1
            or data["leases"][0]["started"]
            < ledger(prior, require_closed=True)["leases"][-1]["through"]
        ):
            raise ValueError("Check prior receipts")
        extra = data["throughCurrentStopsUSD"]
        used = data["estimatedUSD"]
    elif closed or (lease / "requested.json").exists():
        raise ValueError("Check placement")
    else:
        extra = (RATE + DISK) * MAX / 60
        used = 0
    if first + extra > min(BUDGET, ceiling):
        raise ValueError("Check budget")
    return dict(
        estimatedUSD=round(first + used, 5),
        throughStopUSD=round(first + extra, 5),
        budgetUSD=BUDGET,
    )


def account(closed=False):
    return cost(ROOT, OLD, previous(closed=True)["estimatedUSD"], 4.36, closed)


def execute(
    action,
    names,
    *,
    root,
    limit,
    groups,
    budget,
    check,
    entry,
    fitting=False,
    minutes=MAX,
):
    lease = root / "lease"
    if action in ("budget", "check", "closed"):
        print(budget(closed=action == "closed"))
        if action == "check":
            print(len(check()), "graphs")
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
        "collect",
    ):
        raise ValueError("No online replay or renewal")
    pod.HOME = root
    mode = dict(text_only=not fitting, fitting=fitting)
    session.ROOT = pod.LEASE = lease
    pod.CAMERA, pod.VALIDATION = True, False
    if minutes != MAX and (
        not fitting
        or minutes not in (60, 90, 120, 150)
        or action in ("create", "recover", "quote")
    ):
        raise ValueError("Check existing studio window")
    session.MAX_MINUTES = minutes
    session.GPU, session.DC, session.LIMIT = "NVIDIA A40", "CA-MTL-1", RATE
    if action in ("quote", "create", "setup", "submit", "collect"):
        print(budget(), flush=True)
        # Optional regional masks reuse offline study modules. Keep their
        # process isolated from the controller and verify files again here.
        sp.run(
            [sys.executable, entry, "check"],
            check=True,
            env=dict(os.environ, THRUM_OFFLINE="1"),
        )
        records = {
            n: r
            for tag in groups
            if (root / (tag + ".json")).is_file()
            for n, r in read(root / (tag + ".json")).items()
        }
    if action in ("create", "quote") and (
        (lease / "requested.json").exists() or any(root.glob("*.sent"))
    ):
        raise ValueError("Check prior rental")
    if action == "quote":
        print(session.GPU, session.DC, session.quote())
        return
    if action in ("submit", "collect"):
        if not names or not set(names) <= records.keys():
            raise ValueError("Unplanned")
        if any(
            (records[n]["inputs"] and not fitting)
            or any(
                digest(root / "inputs" / f) != sha
                for f, sha in records[n]["inputs"].items()
            )
            or digest(root / (n + ".json")) != records[n]["graph"]
            for n in names
        ):
            raise ValueError("Changed portrait graph")
        pod.check_batch(root, names, limit)
        if action == "collect":
            direct = session.verify(active=True)
            ssh = session.transport(direct, lease)[0]
            sp.run(
                ssh
                + [
                    "for i in $(seq 1 135); do curl -fsS http://127.0.0.1:8188/system_stats >/dev/null 2>&1 && exit 0; sleep 4; done; tail -c 420 setup.log; exit 1"
                ],
                check=True,
            )
            pod.main("submit", *names, **mode)
            print("Submitted", len(names), flush=True)
            while names:
                i = 1 if names[0] == "control" else min(4, len(names))
                group, names = names[:i], names[i:]
                pod.main("fetch", *group, **mode)
                print("Retrieved", group, flush=True)
            return
    if action == "fetch":
        if not names or not set(names) <= {p.stem for p in root.glob("*.sent")}:
            raise ValueError("Unsubmitted name")
    return pod.main(action, *names, **mode)


def main(action, *names):
    return execute(
        action,
        names,
        root=ROOT,
        limit=LIMIT,
        groups=GROUPS,
        budget=account,
        check=planned,
        entry=__file__,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
