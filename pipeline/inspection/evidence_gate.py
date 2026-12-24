"""Audit what went into a solve before trying a new shape.

An observation is a constraint only if its path to the solver is known.
A sensitivity study can disprove a claimed correspondence. Passing it
cannot establish which feature was observed or which lens was correct.
"""

from math import hypot
from inspection.records import number, signature, token


def identities(row, variants, original="recorded"):
    """Vary the camera while keeping the observed pixel patch fixed."""
    if len(set(variants)) != len(variants) or not variants or original in variants:
        raise ValueError("Need distinct independent camera probes")
    values = row["models"]
    keys = [original, *variants]
    old = values[original]
    if row["used"] != old["used"] or any(
        values[k].get("index", row["index"]) != row["index"] for k in keys
    ):
        raise ValueError("Changed patch or solver admission")
    for k in keys:
        v = values[k]
        if v["used"] and (v["number"] is None or v["disputed"]):
            raise ValueError("Untraceable solver label")
    if row["used"] and not (
        row.get("initial_rows", 0) > 0 and number(row.get("initial_gradient"))
    ):
        raise ValueError("Missing solver attribution")
    changes = [k for k in variants if values[k]["number"] != old["number"]]
    lost = [k for k in variants if not values[k]["used"]]
    # Some callers compare a subset of the available lenses.
    if set(keys) == values.keys() and bool(changes) != row["unstable"]:
        raise ValueError("Invalid instability receipt")
    return dict(
        used=row["used"],
        changes=changes,
        rejected=lost,
        numbers={k: values[k]["number"] for k in keys},
        cause=(
            "unused"
            if not row["used"]
            else "identity" if changes else "admission" if lost else "stable"
        ),
    )


def measure(samples, reference, metric):
    """Match the actual junction IDs and views, not just the sample count."""
    distances = []
    for view, ids in samples.items():
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate observation")
        for key in ids:
            obs = reference["points"][key]["views"][view]
            if metric in obs:
                x, y = obs[metric]
                if not number(x) or not number(y):
                    raise ValueError("Nonfinite residual")
                distances.append(hypot(x, y))
    if not distances:
        return 0, None
    return len(distances), hypot(*distances) / len(distances) ** 0.5


def rigid_comparison(reference, controls, metric):
    """Compare equivalent inputs to a visibility control. Abstain on partial matches.

    A high ratio is a sensitivity flag. Ranges from two controls on a single
    subject are not a statistical acceptance interval or a physical floor.
    """
    if len(controls) < 2:
        raise ValueError("Need two distinct controls")
    sample_keys = set()
    values = []
    for c in controls:
        probes = c["material"][metric]
        trial = c["seam"][metric]
        photo = c["source"][metric]
        n, rms = measure(c["samples"], reference, metric)
        if not n or any(v["n"] != n for v in (probes, trial, photo)):
            return dict(reason="coverage")
        if not number(probes["max"]) or not 0 <= probes["max"] <= 1e-4:
            raise ValueError("Rigid projection failed")
        if not number(photo["rms"]) or abs(rms - photo["rms"]) > 1e-6:
            raise ValueError("Different photo residuals")
        if not number(trial["rms"]) or trial["rms"] < 0:
            raise ValueError("Invalid seam control")
        sample_keys.add(signature({v: sorted(ids) for v, ids in c["samples"].items()}))
        values.append(trial["rms"])
    if len(sample_keys) != 1 or reference["means"][metric]["n"] != n:
        return dict(reason="different observations")
    return dict(
        count=n, rms=rms, low=min(values), high=max(values), sample=sample_keys.pop()
    )


def decision(report):
    """Return all blocking paths, preserving the distinction between absent
    evidence, an upstream exclusion and a measurement that entered a solve.
    """
    holds = []
    unseen = []
    excluded = []
    stages = set()
    for path, row in sorted(report["rows"].items()):
        entry = row.get("attribution")
        if entry is None:
            continue
        category = token(entry["stage"])
        flag = token(entry["reason"])
        event = dict(path=path, stage=category, reason=flag)
        if not entry["in_scope"]:
            excluded.append(event)
            continue
        stages.add(category)
        if entry["result"] == "unknown":
            unseen.append(event)
        elif entry["result"] == "hold":
            holds.append(event)
        elif entry["result"] != "checked":
            raise ValueError("Unknown decision")
    if not stages:
        raise ValueError("No participating evidence")
    return dict(
        state="investigate" if holds else "insufficient" if unseen else "review",
        holds=holds,
        unknown=unseen,
        excluded=excluded,
        stages=sorted(stages),
    )
