"""Price post-test observations separately from the original locked study."""

import json
from pathlib import Path
import ledger

HERE = Path(__file__).resolve().parent


def costs():
    baseline = json.loads((HERE / "attempts.json").read_bytes())
    original = ledger.ledger()
    previous = {
        tuple(r[k] for k in ("name", "role", "attempt")): r
        for r in baseline["attempts"]
    }
    extra = []
    for row in original["attempts"]:
        old = previous.pop(tuple(row[k] for k in ("name", "role", "attempt")), None)
        if old is None:
            # Clothed design proposals are priced separately in look_review.py.
            if not row["role"].startswith("fieldlook"):
                extra.append(row)
        elif old != row:
            raise ValueError("Original receipt changed")
    if previous:
        raise ValueError("Missing original receipts")
    root = ledger.BANK
    try:
        ledger.BANK = root / "swimmer-v2"
        extra.extend(ledger.ledger()["attempts"])
    finally:
        ledger.BANK = root
    return dict(
        attempts=extra,
        requests=len(extra),
        unpriced=sum(r["usd"] is None for r in extra),
        seconds=round(sum(r["seconds"] or 0 for r in extra), 3),
        forecastUSD=sum(r["forecast"] for r in extra),
        usd=round(sum(r["usd"] or 0 for r in extra), 6),
        rates=original["rates"],
    )


if __name__ == "__main__":
    print(json.dumps(costs(), indent=2))
