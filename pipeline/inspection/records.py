"""Stable identities for tests, rejection records and measured regressions."""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import math
from statistics import median
import re

SCHEMA = "thrum.inspection.1"
ALERT = {
    "deficit",
    "missing",
    "misdirected",
    "weak_motion",
    "opposed",
    "excess",
    "failed",
}
GAPS = {"insufficient", "skipped", "unavailable", "rejected", "weak"}


def token(s):
    if not isinstance(s, str) or not re.fullmatch(
        r"[a-zA-Z0-9][A-Za-z0-9_.-]{0,89}", s
    ):
        raise ValueError("Invalid run, stage or region name")
    return s


def stream(x):
    return json.dumps(
        x, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def signature(x):
    return hashlib.sha256(stream(x)).hexdigest()


def checksum(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def contract(paths):
    return signature({p.name: checksum(p) for p in paths})


def number(x):
    return x is not None and type(x) in (float, int) and math.isfinite(x)


class Record:
    def __init__(self, actor, stage, source, split, kind, rules):
        self.header = dict(
            schema=SCHEMA,
            actor=token(actor),
            stage=token(stage),
            asset=token(source),
            split=token(split),
            kind=token(kind),
            rules=token(rules),
        )
        self.rows = {}
        self.cases = {}

    def case(self, action, view, inputs, **meta):
        key = token(action) + "/" + token(view)
        if key in self.cases:
            raise ValueError("Duplicate case")
        self.cases[key] = dict(inputs=signature(inputs), **meta)
        return key

    def add(
        self,
        case,
        zone,
        channel,
        state,
        unit,
        *,
        error=None,
        tolerance=0.0,
        coverage=1.0,
        **data,
    ):
        name = "/".join([case, token(zone), token(channel)])
        if name in self.rows or case not in self.cases:
            raise ValueError("Duplicate or unknown measurement")
        if not (
            number(coverage)
            and 0.0 <= coverage <= 1.0
            and number(tolerance)
            and tolerance >= 0.0
        ):
            raise ValueError("Invalid coverage or tolerance")
        if (error is None and state not in GAPS) or (
            error is not None and (not number(error) or error < 0)
        ):
            raise ValueError("Missing or invalid error")
        self.rows[name] = dict(
            status=token(state),
            unit=unit,
            error=error,
            tolerance=tolerance,
            coverage=coverage,
            **data,
        )

    def result(self, **meta):
        return dict(self.header, cases=self.cases, rows=self.rows, meta=meta)

    def save(self, out, **meta):
        if not self.cases or not self.rows:
            raise ValueError("Empty evaluation")
        data = self.result(**meta)
        buf = stream(data)
        with (out / "report.json").open("xb") as h:
            h.write(buf + b"\n")
        return data


def compare(a, b):
    """Refuse cross-experiment substitution. Preserve losses of coverage."""
    for k in ("schema", "actor", "split", "kind", "rules"):
        if not a.get(k) or a[k] != b.get(k):
            raise ValueError(f"Different {k}")
    if a["schema"] != SCHEMA:
        raise ValueError("Unsupported report")
    for k in a["cases"].keys() & b["cases"].keys():
        if a["cases"][k]["inputs"] != b["cases"][k]["inputs"]:
            raise ValueError(f"Changed evidence or evaluation settings for {k}")
    changes = {}
    for key in sorted(a["rows"].keys() | b["rows"].keys()):
        before = a["rows"].get(key)
        after = b["rows"].get(key)
        if before is None:
            changes[key] = dict(change="new")
            continue
        if after is None:
            changes[key] = dict(change="lost")
            continue
        if before["unit"] != after["unit"] or before["tolerance"] != after["tolerance"]:
            raise ValueError(f"Incompatible metric for {key}")
        state = "stable"
        x, y = before["error"], after["error"]
        budget = before["tolerance"]
        lost = after["coverage"] + 0.10 < before["coverage"]
        paired = {}
        if (
            before["status"] not in GAPS
            and after["status"] not in GAPS
            and ("stations" in before or "stations" in after)
        ):
            # Comparing medians over different visible material can reward
            # hiding the worst patches. Score the exact overlap, and keep
            # the lost count even when new visible samples replace them.
            p = before.get("stations")
            q = after.get("stations")
            if not all(
                isinstance(d, dict)
                and d
                and all(number(v) and v >= 0 for v in d.values())
                for d in (p, q)
            ):
                raise ValueError(f"Incompatible material stations for {key}")
            shared = p.keys() & q.keys()
            paired = dict(
                common=len(shared),
                dropped=len(p) - len(shared),
                added=len(q) - len(shared),
            )
            lost |= len(shared) < 0.9 * len(p)
            x = median(p[i] for i in shared) if shared else None
            y = median(q[i] for i in shared) if shared else None
        if before["status"] in GAPS and after["status"] in GAPS:
            state = "unmeasured"
        elif before["status"] in GAPS:
            state = "new"
        elif after["status"] in GAPS or lost or (x is not None and y is None):
            state = "lost"
        elif not (number(x) and number(y)):
            state = "unmeasured" if y is None else "new"
        elif after["status"] in ALERT and before["status"] not in ALERT | GAPS:
            state = "regressed"
        elif y > x + budget:
            state = "regressed"
        elif y < x - budget:
            state = "improved"
        changes[key] = dict(
            change=state,
            **paired,
            old=x,
            new=y,
            delta=round(y - x, 5) if number(x) and number(y) else None,
        )
    return dict(
        schema=SCHEMA,
        actor=a["actor"],
        kind=a["kind"],
        before=signature(a),
        after=signature(b),
        rows=changes,
        regression=any(c["change"] in ("lost", "regressed") for c in changes.values()),
    )
