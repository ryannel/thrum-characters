"""Private Krea rentals only, from local provider receipts. No network calls."""

import argparse
from datetime import datetime
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / ".cache/krea83"
BUDGET = 15.0
# Ephemeral container size × monthly estimate, amortized per hour.
DISK = 180 * 0.10 / 720


def ledger(root=BASE, require_closed=False):
    items = []
    spent = reserved = 0.0
    tickets = set()
    dates = []
    for path in sorted([root / "lease", *root.glob("*-lease")]):
        if not (path / "pod.json").exists():
            if (path / "requested.json").exists():
                raise ValueError(f"{path.name} has an unresolved request")
            continue

        def read(name):
            return json.loads((path / (name + ".json")).read_bytes())

        pod = read("pod")
        bill = read("billing")
        if (
            pod["id"] in tickets
            or pod["name"] != bill["name"]
            or pod["rate"] != bill["cost"]
            or not 0 < bill["cost"] <= 0.59
            or bill["dataCenterId"] != "CA-MTL-1"
        ):
            raise ValueError("Check Krea controller receipts")
        tickets.add(pod["id"])
        start, checked, stop = [
            datetime.fromisoformat(bill[k]) for k in ("createdAt", "checked", "stopAt")
        ]
        closed = (path / "deleted.json").exists()
        if closed:
            row = read("deleted")
            if row["id"] != pod["id"]:
                raise ValueError("Unrelated deletion")
            end = datetime.fromisoformat(row["verified"])
        elif require_closed:
            raise ValueError(f"{path.name} has no verified deletion")
        else:
            end = checked
        duration_bound = 9001 if path == BASE / "fitting/lease" else 7201
        if (
            not start <= checked <= end
            or start >= stop
            or (stop - start).total_seconds() > duration_bound
        ):
            raise ValueError("Time record out of range")
        seconds = (end - start).total_seconds()
        rate = bill["cost"] + DISK
        share = seconds * rate / 3600
        reserve = 0 if closed else max(0, (stop - end).total_seconds()) * rate / 3600
        spent += share
        reserved += reserve
        dates.append((start, end))
        items.append(
            dict(
                lease=path.name,
                region=bill["dataCenterId"],
                state="deleted" if closed else bill["status"],
                started=start.isoformat(),
                through=end.isoformat(),
                stop=stop.isoformat(),
                rate=rate,
                seconds=round(seconds, 2),
                estimatedUSD=round(share, 5),
                remainingToStopUSD=round(reserve, 5),
            )
        )
    if not items or spent + reserved > BUDGET:
        raise ValueError("Check receipts and budget")
    dates.sort()
    if any(dates[k - 1][1] > dates[k][0] for k in range(1, len(dates))):
        raise ValueError("Overlapping Krea leases")
    return dict(
        budgetUSD=BUDGET,
        estimatedUSD=round(spent, 5),
        throughCurrentStopsUSD=round(spent + reserved, 5),
        leases=sorted(items, key=lambda q: q["started"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--closed", action="store_true")
    print(json.dumps(ledger(require_closed=cli.parse_args().closed), indent=2))
