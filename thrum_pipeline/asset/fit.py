"""One measured plane feeds an existing procedural structure. Record the assumptions."""

import cv2
import numpy as np
from ..receipts import atomic_write_json, atomic_write_bytes
from ..buildings.city.plan import plans
from .capture import frame, inventory, read, digest
from .brief import defaults, style
from .measure import bounds, detect, assign, division


def solve(b, records, cal):
    a, e, grade = cal
    sx = b["frontage_m"] / (e - a)
    rows = np.array(defaults(b), float)
    raw = np.full_like(rows, np.nan)
    flags = []
    for t in records:
        i, j = t["row"] - 1, t["column"] - 1
        if box := t["pixels"]:
            x, y, w, h = box
            raw[i, j] = np.array([x + w * 0.5 - a, grade - y - h, w, h]) * sx
            t["metres_at_width"] = raw[i, j].round(5).tolist()
        else:
            flags.append(f"No observation for row {i + 1}, column {j + 1}")

    def numbers(v, default):
        return float(np.nanmedian(v)) if np.isfinite(v).any() else default

    # Generated orthographic images routinely violate metric scale. Use one vertical
    # scale to accommodate the full set of sills, then bound only construction conflicts.
    first = numbers(raw[0, :, 1], rows[0, 0, 1])
    # Fit the sill offset and ceiling first. A low sill is preferable to a stretched elevation.
    sill = round(float(np.clip(first - 3.50, 0.46, 0.85)), 3)
    desired = np.clip(first, 3.50 + sill, 4.52 + sill)
    factor = float(np.clip(desired / max(first, 0.001), 0.74, 1.35))
    if abs(factor - 1) > 0.08:
        flags.append(
            f"Facade height needs {factor:.3f}x the width-based scale for the shop and sill"
        )
    calibrated = raw.copy()
    calibrated[:, :, [1, 3]] *= factor
    for j in range(rows.shape[1]):
        col = calibrated[:, j]
        rows[:, j, 0] = numbers(col[:, 0], rows[0, j, 0])
        rows[:, j, 2] = np.clip(numbers(col[:, 2], rows[0, j, 2]), 0.69, 1.52)
    for i, level in enumerate(rows):
        target = numbers(calibrated[i, :, 1], level[0, 1])
        low, high = (
            (3.50 + sill, 4.52 + sill)
            if not i
            else (rows[i - 1, 0, 1] + 2.66, rows[i - 1, 0, 1] + 3.45)
        )
        level[:, 1] = np.clip(target, low, high)
    for i, level in enumerate(rows):
        maximum = (
            rows[i + 1, 0, 1] - level[0, 1] - sill - 0.40 if i + 1 < len(rows) else 2.26
        )
        level[:, 3] = np.clip(numbers(calibrated[i, :, 3], level[0, 3]), 1.06, maximum)
    if (
        np.min(rows[:, :, 0] - rows[:, :, 2] / 2) < 0.33
        or np.max(rows[:, :, 0] + rows[:, :, 2] / 2) > b["frontage_m"] - 0.33
        or np.min(np.diff(rows[:, :, 0]) - (rows[:, 1:, 2] + rows[:, :-1, 2]) / 2)
        < 0.34
    ):
        flags.append(
            "Fitted columns do not leave masonry. Reverted to the brief spacing."
        )
        rows[:, :, [0, 2]] = np.array(defaults(b))[:, :, [0, 2]]
    for t in records:
        i, j = t["row"] - 1, t["column"] - 1
        t["built"] = rows[i, j].round(3).tolist()
        if t["pixels"]:
            delta = float(np.max(np.abs(rows[i, j] - calibrated[i, j])))
            t["construction_adjustment_m"] = round(delta, 4)
            if delta > 0.3:
                flags.append(
                    f"Check row {i + 1}, column {j + 1}. Frame changed {delta:.2f} m after scale"
                )
    return (
        rows.round(3).tolist(),
        dict(
            left=a,
            right=e,
            grade=grade,
            metres_per_pixel=[sx, sx * factor],
            vertical_scale=factor,
            sill_m=sill,
        ),
        flags,
    )


def roof(img, cal):
    a, b, g = cal
    ink = np.mean(img[:g, a:b], axis=2) < 218
    top = np.argmax(ink, axis=0)
    w = b - a
    ridge = np.median(top[w // 3 : 2 * w // 3])
    return max(
        1,
        sum(
            int(np.percentile(values, 22) < ridge - 0.045 * w)
            for values in (top[: w // 5], top[-w // 5 :])
        ),
    )


def revisions(b, directory, sha, edits):
    spec = read(edits) if edits else {}
    if set(spec) - {"source", "calibration", "openings", "joinery", "reason", "stacks"}:
        raise ValueError("Check the correction file")
    if edits and (spec.get("source") != sha or not spec.get("reason")):
        raise ValueError("Corrections need the exact front image digest and a reason")
    return spec


def apply(records, rev, img):
    seen = set()
    for adj in rev.get("openings", []):
        slot = (adj["row"], adj["column"])
        match = [t for t in records if (t["row"], t["column"]) == slot]
        if len(match) != 1 or slot in seen:
            raise ValueError("Unknown or duplicate correction slot")
        seen.add(slot)
        x, y, w, h = adj["pixels"]
        if not (
            all(type(v) is int for v in (x, y, w, h))
            and 0 <= x < x + w <= img.shape[1]
            and 0 <= y < y + h <= img.shape[0]
        ):
            raise ValueError("Corrections use in-bounds x,y,width,height pixels")
        t = match[0]
        t.update(original=t["pixels"], source="revision", pixels=adj["pixels"])
    return records


def overlay(image, records, axis):
    plate = image.copy()
    sx, sy = axis["metres_per_pixel"]
    for t in records:
        if t["pixels"]:
            a, e, w, h = t["pixels"]
            cv2.rectangle(plate, (a, e), (a + w, e + h), (25, 203, 255), 5, cv2.LINE_AA)
        x, z, w, h = t["built"]
        a = round((x - w / 2) / sx + axis["left"])
        v = round(axis["grade"] - (z + h) / sy)
        cv2.rectangle(
            plate,
            (a, v),
            (round(a + w / sx), round(v + h / sy)),
            (246, 231, 15) if t["pixels"] else (36, 14, 244),
            3,
            cv2.LINE_AA,
        )
    return plate


def fit(b, directory, corrections=None, *, write=True):
    inputs = inventory(b, directory, ["front"])
    if inputs["missing"]:
        raise FileNotFoundError("Capture the concept and front elevation first")
    key = inputs["frames"][-1]["sha256"]
    source = frame(directory, "front")
    img = cv2.imread(str(source))
    spec = revisions(b, directory, key, corrections)
    cal = spec.get("calibration") or bounds(img)
    observations = detect(img, b, cal)
    records = apply(assign(observations, b, cal), spec, img)
    rows, axis, flags = solve(b, records, cal)
    pattern = division(img, records)
    profile = {"stacks": spec.get("stacks", roof(img, cal)), "sill_m": axis["sill_m"]}
    if pattern:
        profile["joinery"] = spec.get("joinery", [pattern["columns"], pattern["rows"]])
    layout = dict(
        length=b["frontage_m"],
        seed=b.get("seed", 0),
        lots=[dict(id=b["id"], width=b["frontage_m"], floors=rows)],
    )
    art = dict(lots=[style(b) | {"front": profile}])
    p = plans(layout, art, [b["id"]] if b["coverage"] == "walk" else [])[0]
    meta = dict(
        asset=b["id"],
        digest=digest(b),
        front=key,
        sources=[f["sha256"] for f in inputs["frames"]],
        coordinates="pixel xywh from top left; metres x at centre, z at sill, width, height",
        axis=axis,
        joinery=pattern,
        observations=records,
        detected=sum(t["source"] not in ("absent", "revision") for t in records),
        expected=len(records),
        review=flags,
        revisions=spec,
        storeys_m=p.levels,
        inferred=[
            "back and party walls",
            "floor plan, stairs and construction depths",
            "unseen rooms and fittings",
            "shopfront kit from trade",
            "roof pitch",
        ],
    )
    if write:
        path = directory / "fit"
        for name, obj in [("layout", layout), ("style", art), ("evidence", meta)]:
            atomic_write_json(path / (name + ".json"), obj)
        plate = overlay(img, records, axis)
        atomic_write_bytes(
            path / "openings.png", cv2.imencode(".png", plate)[1].tobytes()
        )
    return layout, art, meta
