"""Plan a complete capture. Only an explicit pin can submit unattempted slots."""

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
import capture
from ledger import ledger, price
from recipe import SLOTS, OPTIONAL, BODY, BUDGET, DEVELOPMENT, TEST, VERSION

HERE = Path(__file__).resolve().parent


def hashed(value):
    return capture.digest(json.dumps(value, sort_keys=True).encode())


def slot(name, role):
    return capture.BANK / "inputs" / name / role / "first"


def planned(name, role):
    data, image = capture.plan(name, role)
    if (
        data["calls"] != 1
        or data["retries"] != 0
        or data["forecastUSD"] != BUDGET[role]
    ):
        raise ValueError(f"{role}: recipe exceeds budget")
    return dict(data, attempt="first"), image


def status(name, role, expected):
    path = slot(name, role)
    if not path.exists():
        return dict(state="new")
    if (
        not (path / "submission.json").is_file()
        or not (path / "outcome.json").is_file()
    ):
        return dict(state="unknown", reason="Incomplete receipt at " + str(path))
    old = json.loads((path / "submission.json").read_text())
    if expected != old:
        raise ValueError("Prior request differs at " + str(path))
    outcome = json.loads((path / "outcome.json").read_text())
    usage = outcome.get("usage")
    common = dict(
        seconds=outcome["seconds"],
        usd=price(usage) if usage else None,
        http=outcome.get("http"),
    )
    if outcome["status"] != "received":
        return dict(state=outcome["status"], **common)
    digest, _, _ = capture.parent(name, role)
    if outcome["model"] != old["model"]:
        raise ValueError("Different reported model at " + str(path))
    return dict(state="ready", sha256=digest, **common)


def plan(name):
    if name not in DEVELOPMENT + TEST:
        raise ValueError("Unsupported subject")
    times = ledger()["attempts"]
    rows = {}
    code = {
        k: capture.sha(HERE / k)
        for k in ("generate.py", "capture.py", "recipe.py", "layouts.py")
    }
    # Direct parents may not exist yet. Pin the code generating their requests
    # and the exact design and guide that will produce the first sheet.
    for role, source in SLOTS.items():
        ready = source == "head" or rows[source]["state"] == "ready"
        expected = None
        if ready:
            expected, _ = planned(name, role)
        if role == BODY:
            body = expected
        if not ready and slot(name, role).exists():
            raise ValueError("Missing or unusable parent for " + str(slot(name, role)))
        row = status(name, role, expected)
        if not ready:
            row["state"] = (
                "waiting" if rows[source]["state"] in ("new", "waiting") else "blocked"
            )
        cost = BUDGET[role] if row["state"] in ("new", "waiting") else 0
        timing = [
            s["seconds"]
            for s in times
            if s["size"] == ("8K" if role == BODY else "4K")
            and s["status"] == "received"
        ]
        rows[role] = dict(
            row,
            parent=source,
            forecastUSD=cost,
            typicalSeconds=round(statistics.median(timing))
            if timing and cost
            else None,
            request=hashed(expected) if ready else None,
        )
    # Runtime forecasts may change because another subject finished in the meantime.
    pin = hashed(
        dict(
            version=VERSION,
            name=name,
            code=code,
            body=body,
            slots={
                k: {
                    field: v.get(field)
                    for field in ("state", "sha256", "parent", "request")
                }
                for k, v in rows.items()
            },
        )
    )
    return dict(
        version=VERSION,
        name=name,
        pin=pin,
        guide=body["parent"],
        slots=rows,
        remainingCalls=sum(v["forecastUSD"] > 0 for v in rows.values()),
        retries=0,
        forecastUSD=sum(v["forecastUSD"] for v in rows.values()),
        typicalSerialSeconds=sum(v["typicalSeconds"] or 0 for v in rows.values()),
        pricedUSD=round(sum(v.get("usd") or 0 for v in rows.values()), 6),
        manualReview="Inspect the delivered images once before approval. Offline replay requires no review.",
    )


def generate(name, pin):
    if os.getenv("THRUM_OFFLINE") == "1":
        raise RuntimeError("Offline")
    start = time.monotonic()
    work = plan(name)
    if work["pin"] != pin:
        raise ValueError("Plan changed. Inspect the new plan.")
    outcomes = {}
    for role, source in SLOTS.items():
        if source != "head" and outcomes[source]["state"] != "ready":
            outcomes[role] = dict(state="blocked", parent=source)
            continue
        expected, attachment = planned(name, role)
        state = status(name, role, expected)
        old = work["slots"][role]
        if old.get("request") and old["request"] != hashed(expected):
            raise ValueError("Changed parent before " + role)
        if old["state"] == "ready" and state != {k: old[k] for k in state if k in old}:
            raise ValueError("Changed receipt before " + role)
        if state["state"] == "new":
            if old["state"] not in ("new", "waiting"):
                raise ValueError("A prior receipt disappeared at " + role)
            try:
                capture.send(slot(name, role), expected, attachment)
            except RuntimeError as err:
                state = status(name, role, expected)
                # A declined body-normal slot has an offline fallback. Independent
                # close-ups can still proceed. A quota error halts the batch.
                if (
                    role != OPTIONAL
                    or state.get("http") != 400
                    or state["state"] != "failed"
                ):
                    raise RuntimeError(f"Stopped at {role}: {err}") from err
            state = status(name, role, expected)
        outcomes[role] = state
        if state["state"] != "ready" and not (
            role == OPTIONAL and state.get("http") == 400 and state["state"] == "failed"
        ):
            raise RuntimeError(f"{role} unavailable. No automatic retry.")
    return dict(
        name=name,
        pin=pin,
        seconds=round(time.monotonic() - start, 3),
        outcomes=outcomes,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=DEVELOPMENT + TEST)
    cli.add_argument("--submit", metavar="PLAN_PIN")
    args = cli.parse_args()
    try:
        result = generate(args.name, args.submit) if args.submit else plan(args.name)
        print(json.dumps(result, indent=2))
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(str(exc))
