"""Audit generated AI material and lifetime costs offline. No transport imports."""

from datetime import datetime, timezone
from cache100 import RUNS, LEASE, verify, read, digest, folder, photo, models
import argparse


def clock(s):
    return datetime.fromisoformat(s)


def ledger(d, closed=False):
    rec = read(d / "pod.json")
    observation = read(min((d / "checks").glob("*.json")))
    dead = (d / "deleted.json").is_file()
    if not dead and closed:
        raise RuntimeError("Closure not verified")
    if dead:
        deletion = read(d / "deleted.json")
        if deletion["id"] != rec["id"]:
            raise ValueError("Check removal")
        end = clock(deletion["verified"])
    else:
        end = datetime.now(timezone.utc)
    rate = observation["cost"] + 160 * 0.10 / 720
    elapsed = (end - clock(observation["createdAt"])).total_seconds()
    if elapsed < 0 or observation["dataCenterId"] != rec["site"]:
        raise ValueError("Check billing")
    return dict(
        name=d.name,
        device=rec["device"],
        elapsed=round(elapsed, 2),
        usd=round(rate * elapsed / 3600.0, 5),
        deleted=dead,
    )


def main(a):
    rows = {}
    count = {}
    seconds = {}
    runs = a.keys or [f.parent.name for f in RUNS.glob("*/sent.json")]
    cancelled = {}
    for k in sorted(runs):
        ticket = folder(k) / "cancelled.json"
        if ticket.exists():
            stop = read(ticket)
            sent = read(folder(k) / "sent.json")
            if (
                (folder(k) / "receipt.json").exists()
                or photo(k).exists()
                or stop["outcome"] not in ("interrupted", "removed_from_queue")
                or any(stop.get(t) != v for t, v in sent.items())
                or sent["sha"] != digest(folder(k) / "graph.json")
                or a.keys
            ):
                raise ValueError(f"{k} was cancelled, no replay available")
            cancelled[k] = stop["outcome"]
            continue
        rec = verify(k)
        plan = read(folder(k) / "plan.json")
        if (folder(k) / "sent.json").exists():
            start = read(folder(k) / "sent.json")
            if start["sha"] != plan["sha"] or rec["lease"] != start["lease"]:
                raise ValueError("Different receipt")
            if read(LEASE / rec["lease"] / "models.json") != models():
                raise ValueError("Different models")
        for key, value in plan["inputs"].items():
            if digest(photo(key)) != value:
                raise ValueError("Source changed")
        rows[k] = rec
        model = plan["model"]
        count[model] = count.get(model, 0) + 1
        seconds[model] = seconds.get(model, 0) + rec["seconds"]
        if a.show:
            print(k, model, rec["seconds"], rec["size"], rec["sha"][:12])
    if cancelled:
        print("not rendered", cancelled)
    print("verified", count, "seconds", {k: round(v, 1) for k, v in seconds.items()})
    for f in sorted(LEASE.glob("*/pod.json")):
        print(ledger(f.parent, a.closed))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("keys", nargs="*")
    cli.add_argument("--closed", action="store_true")
    cli.add_argument("--show", action="store_true")
    main(cli.parse_args())
