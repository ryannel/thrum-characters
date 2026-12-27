"""Fit one common shop type to repeated, partially observed lots.

Visual support, per-view measurements and changes to the common module are
separate. A missing pixel never counts as agreement with a fitted module.
"""

from collections import Counter
import numpy as np

from .survey import prior
from ..credits import attribution


def supported(entry, level):
    return (
        entry["score"] >= (1.32 if level else 1.98)
        and entry["pixels"] >= 36
        and entry["leaves"] < 0.31
        and min(entry["edges"][:2]) >= 0.109
        and max(entry["edges"][2:]) >= 0.15
        and entry["contrasts"][0] > 0.057
    )


def mass(entry):
    return entry["score"] * min(1, entry["pixels"] / 135) ** 0.56


def level_template(observations, level, width, course):
    mean = np.asarray(prior(level, width, course))
    good = [
        item["box"]
        for readings in observations[level::3]
        for item in readings
        if supported(item, level)
    ]
    if not good:
        return mean
    template = 0.82 * np.median(good, axis=0) + 0.18 * mean
    template[0] = mean[0]
    return template


def build(spec, views, observations):
    w, n, z = spec["pitch"], spec["count"], spec["course"]
    if len(observations) != n * 3:
        raise ValueError("Check the registered shop interval")
    targets = [level_template(observations, k, w, z) for k in range(3)]
    result = []
    lots = []
    weak = []
    for i in range(n):
        id = f"H{i + 1:02}"
        openings = []
        for level in range(3):
            values = observations[3 * i + level]
            valid = [v for v in values if supported(v, level)]
            flags = []
            centre = targets[level]
            fitted = centre.copy()
            if valid:
                b = np.array([v["box"] for v in valid])
                weights = [mass(v) for v in valid]
                diff = np.average(b, axis=0, weights=weights) - centre
                fitted += np.array([0.24, 0.17, 0.24, 0.14]) * diff.clip(-0.46, 0.46)
                if np.any(np.ptp(b, axis=0) > [0.5, 0.36, 0.52, 0.52]):
                    flags.append("views disagree")
                if max(weights) < (1.33 if level else 1.92):
                    flags.append("weak detail")
                if max(v["pixels"] for v in valid) < 64:
                    flags.append("foreshortened")
            else:
                flags.append("no clear view")
            x, base, size, h = fitted
            if level == 0:
                x = np.clip(x, w / 2 - 0.056, w / 2 + 0.056)
                size = np.clip(size, 2.025, 2 * min(x, w - x) - 2.208)
                base = np.clip(base, 0.43, 0.735)
                h = np.clip(h, 1.96, z - base - 0.54)
            else:
                size = np.clip(size, 1.46, min(2.94, 2 * min(x, w - x) - 1.12))
                if level == 1:
                    base = np.clip(base, z + 0.134, z + 0.45)
                    h = np.clip(h, 1.9, 2.64)
                else:
                    base = max(base, openings[1][1] + openings[1][3] + 0.664)
                    h = np.clip(h, 1.46, 2.295)
            box = [round(float(t), 3) for t in (x, base, size, h)]
            openings.append(box)
            delta = max(
                (max(abs(a - b) for a, b in zip(v["box"], box)) for v in valid),
                default=0,
            )
            if delta > 0.36:
                flags.append("fit over 36 cm")
            result.append(
                dict(
                    lot=id,
                    level=level,
                    bay=1,
                    box=box,
                    state="inferred"
                    if not valid
                    else "review"
                    if flags
                    else "observed",
                    flags=flags,
                    support=[v["view"] for v in valid],
                    evidence=values,
                    largest_change=round(delta, 4) if valid else None,
                )
            )
        if all(not item["support"] for item in result[-3:]):
            weak.append(dict(id=id, reason="Whole address lacks visible detail"))
        lots.append(
            dict(
                id=id,
                width=w,
                display=openings[0],
                floors=[[box] for box in openings[1:]],
                eave=0,
            )
        )
    eave = round(
        max(lot["floors"][-1][0][1] + lot["floors"][-1][0][3] for lot in lots) + 0.612,
        3,
    )
    for lot in lots:
        lot["eave"] = eave
    notices = list(dict.fromkeys(t for view in views if (t := attribution(view))))
    layout = dict(
        family="harbour",
        kit="bow",
        count=n,
        length=round(n * w, 3),
        course=z,
        cuts=[round(i * w, 3) for i in range(n + 1)],
        lots=lots,
        method="Repeated bow-front shops. One display and two upper casements per address.",
        scale_basis=spec["basis"],
        sources=[v["image_sha256"] for v in views],
        openings=result,
        issues=weak,
    )
    if notices:
        layout["credit"] = " ".join(notices)
    return layout


def summary(layout):
    counts = Counter()
    gains = []
    for view in range(len(layout["sources"])):
        slots = [
            (slot["lot"], slot["level"])
            for slot in layout["openings"]
            if view + 1 in slot["support"]
        ]
        fresh = [s for s in slots if s not in counts]
        counts.update(slots)
        gains.append(
            dict(
                view=view + 1,
                supported=len(slots),
                increment=len(fresh),
                seen=len(counts),
                both=sum(v > 1 for v in counts.values()),
            )
        )
    need = [f"{s['lot']}.{s['level']}" for s in layout["openings"] if not s["support"]]
    return dict(
        support=gains,
        states=Counter(p["state"] for p in layout["openings"]),
        issues=layout["issues"],
        no_support=need,
    )
