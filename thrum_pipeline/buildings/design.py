"""Reject layouts the single-hall kit cannot construct before starting Blender."""

import math

from .survey import SIDES


def numeric(value, lo, hi, field):
    if (
        type(value) not in (float, int)
        or not math.isfinite(value)
        or not lo <= value <= hi
    ):
        raise ValueError(f"{field} must be in [{lo}, {hi}] metres")


def validate(d):
    numeric(d["width"], 5, 14, "width")
    numeric(d["depth"], 6, 30, "depth")
    numeric(d["eaves"], 3, 7, "eaves")
    numeric(d["rise"], 1, d["width"] * 0.5, "rise")
    if set(d["walls"]) != set(SIDES):
        raise ValueError("Expected front, right, rear and left elevations")
    style = d.get("style", "brick")
    if style not in ("brick", "timber"):
        raise ValueError("Unknown building style")
    entrances = []
    for side, wall in d["walls"].items():
        gable = side in ("front", "rear")
        half = d["width" if gable else "depth"] / 2
        boxes = []
        for a in wall:
            kind = a["kind"]
            if kind not in ("window", "door", "round") or (
                style == "timber" and kind == "round"
            ):
                raise ValueError(f"Unsupported opening {kind} for {style}")
            x, w, z, h = (a[k] for k in ("center", "width", "sill", "height"))
            numeric(
                w,
                1.65 if kind == "door" else 0.45,
                4 if kind == "door" else 2.8,
                "width",
            )
            numeric(x, -half + 0.66 + w / 2, half - 0.66 - w / 2, f"{side} center")
            if kind == "door":
                entrances.append(a)
                if side != "front":
                    raise ValueError(
                        "The hall currently supports a front entrance only"
                    )
                numeric(z, 0.07, 0.5, "threshold")
                numeric(h, 2.4, 5, "door height")
            else:
                numeric(z, 0.75, d["eaves"] + d["rise"], "sill")
                numeric(
                    h,
                    w / 2 + 0.3 if kind == "window" and style == "brick" else 0.45,
                    5,
                    "height",
                )
            if kind == "round" and abs(w - h) > 1e-5:
                raise ValueError("Oculus requires equal width and height")
            if kind == "round" and gable:
                limit = d["eaves"] + d["rise"] * (1 - (abs(x) + w / 2) / half) - 0.39
            else:
                limit = d["eaves"] - (0.55 if style == "brick" else 0.25)
            if z + h > limit + 0.02:
                raise ValueError(f"Opening exceeds roof clearance on {side} at {x}")
            if style == "brick" and side == "rear" and abs(x) - w / 2 < 0.83:
                raise ValueError("Rear opening intersects chimney breast")
            for u, v, low, high in boxes:
                if x + w / 2 > u and x - w / 2 < v and z + h > low and z < high:
                    raise ValueError(f"Opening overlap on {side} at {x}")
            gap = 0.55 if style == "brick" else 0.32
            boxes.append((x - w / 2 - gap, x + w / 2 + gap, z - gap, z + h + gap))
    if len(entrances) != 1:
        raise ValueError("Expected one double door")
