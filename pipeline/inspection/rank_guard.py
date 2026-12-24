"""Audit competing ranks on the exact same measured pixels.

A score reversal or a lower residual on an intentionally wrong control
blocks using the disputed labels as anatomical anchors. No positive score
can certify the identity of a photographic crown.
"""

from math import hypot, isclose
from inspection.records import number


def alternative(key, view):
    if view not in ("left", "right"):
        raise ValueError("Check profile")
    side = "L" if view == "left" else "R"
    if key not in (side + "1", side + "2", side + "3"):
        raise ValueError("Check observed profile sequence")
    return "M" if key.endswith("1") else side + str(int(key[1]) - 1)


def cohort(data, profile=None):
    """Match the full set of site IDs, undoing the deliberate relabeling."""
    scores = {}
    for view, records in data["errors"].items():
        if view == profile:
            side = "L" if profile == "left" else "R"
            ids = {
                alternative(side + str(j), profile): side + str(j) for j in range(1, 4)
            }
            if set(records) != set(ids):
                raise ValueError("Missing or repeated profile sample")
        else:
            ids = {k: k for k in records}
        for site, key in ids.items():
            val = records[site]
            if len(val) != 2 or not all(number(e) for e in val):
                raise ValueError("Bad residual")
            scores[view, key] = hypot(*val)
    if not scores:
        raise ValueError("No valid sites")
    r = hypot(*scores.values()) / len(scores) ** 0.5
    info = data["total"]
    if (
        len(scores) != info["n"]
        or data["observations"] != len(scores)
        or not isclose(r, info["rms"], abs_tol=0.00001)
    ):
        raise ValueError("Coverage or residual disagreement")
    return set(scores), r


def sensitivity(arms, side, *, ground_truth=False):
    """All arms must use identical observations in both assignments."""
    if not {"fixed", "refit"}.issubset(arms):
        raise ValueError("Check fixed and reassessed camera tests")
    expected = None
    checks = {}
    problems = []
    for name, pair in arms.items():
        first, x = cohort(pair["ordinal"])
        second, y = cohort(pair[side], side)
        if expected is None:
            expected = first
        if first != expected or second != expected:
            raise ValueError("Scored different observations")
        better = "tie" if abs(y - x) < 1.0e-5 else "ordinal" if y > x else "shifted"
        if ground_truth and better != "ordinal":
            problems.append("failed_control_" + name)
        checks[name] = dict(ordinal=x, shifted=y, delta=y - x, winner=better)
    chosen = {d["winner"] for d in checks.values()}
    if len(chosen) > 1:
        problems.append("reversal")
    if "tie" in chosen:
        problems.append("unresolved")
    if not ground_truth and "shifted" in chosen:
        problems.append("competing_assignment")
    return dict(
        observations=len(expected),
        comparisons=checks,
        failures=problems,
        status="hold" if problems else "checked",
    )


def gate(study, controls, objective=6.0):
    """Return holds and missing measurements separately. A pass has limited scope."""
    if not number(objective) or objective <= 0 or not controls:
        raise ValueError("Require controls")
    blocked = []
    for k, item in study["held"].items():
        m = study["fit"]["teeth"]["errors"][k]
        pred = item["prediction"]
        if (
            set(pred["errors"]) != {k}
            or set(m) != set(pred["errors"][k])
            or k in item["fit"]["teeth"]["errors"]
        ):
            raise ValueError("Changed or leaked held view")
        cohort(pred)
        for tag, r in (
            ("prediction", pred["total"]),
            ("joint", study["fit"]["teeth"]["by_view"][k]),
        ):
            if not number(r.get("rms")) or r["n"] != len(m):
                raise ValueError("Missing prediction")
            if r["rms"] > objective:
                blocked.append(dict(stage=tag, view=k, rms=r["rms"]))
    if set(study["held"]) != set(study["fit"]["teeth"]["errors"]):
        raise ValueError("Incomplete cross-validation")
    for profile in ("left", "right"):
        for name, cases in controls.items():
            rec = cases[profile]
            if rec["status"] != "checked":
                blocked.append(
                    dict(stage="rank", view=profile, case=name, causes=rec["failures"])
                )
    return dict(
        status="hold" if blocked else "checked",
        issues=blocked,
        diagnostic_rms_px=objective,
    )
