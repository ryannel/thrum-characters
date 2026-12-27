"""Combine independent surveyed elevations and seeded filling rows without rescaling."""

from pathlib import Path
import math
import json
from .district import check_grid, CROSS, WIDTH
from .recipe import recipe
from .compile import fingerprint
from .neighbourhood import landscape, curate
from .plan import plans
from .timber import plans as timber
from ...receipts import sha256_file, atomic_write_json


def validate(survey, style):
    family = survey.get("family", "terrace")
    if family not in ("terrace", "timber", "harbour"):
        raise ValueError(f"Unknown street family {family}")
    if survey.get("issues") or len(survey["lots"]) != survey.get(
        "count", len(survey["lots"])
    ):
        raise ValueError(
            "Incomplete survey. Account for all addresses before allocating land."
        )
    if family == "harbour":
        from .harbour.plan import plans as make
    else:
        make = timber if family == "timber" else plans
    lots = make(survey, style)
    span = round(sum(p.w for p in lots), 3)
    reported = survey.get("length", span)
    if not math.isfinite(reported) or abs(reported - span) > 0.0021:
        raise ValueError("Declared frontage disagrees with sum of measured widths")
    if "public_space" in survey:
        landscape(survey["public_space"], span)
    return span


def collect(spec):
    """Read inputs and validate the entire block list before making a directory."""
    data = json.loads(spec.read_text())
    if (
        set(data) != {"blocks"}
        or not isinstance(data["blocks"], list)
        or not 1 <= len(data["blocks"]) <= 12
    ):
        raise ValueError("Supply 1–12 blocks")
    receipts = {}
    rows = {}
    cells = []
    spans = []
    start = 0.0
    for index, block in enumerate(data["blocks"]):
        if not {"north", "south"} <= set(block) <= {"north", "south", "length"}:
            raise ValueError(
                "Every block has a north and a south side and an optional length"
            )
        span = block.get("length")
        sides = []
        # Either side may supply the measurement for the other.
        for side, key in enumerate(("north", "south")):
            name = ("N" if not side else "S") + f"{index + 1:02}"
            item = block[key]
            if not isinstance(item, dict):
                raise ValueError("Supply a row object")
            sides.append((name, item))
            if "layout" in item or "style" in item:
                if (
                    not {"layout", "style"}
                    <= set(item)
                    <= {"layout", "style", "accept_draft", "market_seed"}
                ):
                    raise ValueError("Use layout and style files for imported rows")
                f, g = (spec.parent / item[k] for k in ("layout", "style"))
                survey, style = json.loads(f.read_text()), json.loads(g.read_text())
                width = validate(survey, style)
                if span is not None and abs(span - width) > 0.0021:
                    raise ValueError(
                        f"Unequal street sides at {name}. Revise the lots, no implicit stretch."
                    )
                span = span if span is not None else width
                uncertain = [
                    r
                    for r in survey.get("openings", [])
                    if r.get("state") in ("inferred", "review")
                ]
                if uncertain and item.get("accept_draft") is not True:
                    raise ValueError(
                        f"{name} has {len(uncertain)} uncertain openings. Review or explicitly accept_draft."
                    )
                rows[name] = (survey, style)
                receipts[name] = dict(
                    origin="imported",
                    survey=sha256_file(f),
                    style=sha256_file(g),
                    uncertain=len(uncertain),
                )
            elif not {"seed", "count"} <= set(item) <= {"seed", "count", "market_seed"}:
                raise ValueError("Use count and seed for generated sides")
        if (
            type(span) not in (int, float)
            or not math.isfinite(span)
            or not 14 <= span <= 72
        ):
            raise ValueError("Use a measured row or a 14–72 m block length")
        span = round(float(span), 3)
        spans.append(span)
        for side, (name, item) in enumerate(sides):
            if name in rows:
                survey, style = rows[name]
            else:
                if (
                    type(item["seed"]) is not int
                    or type(item["count"]) is not int
                    or not 2 <= item["count"] <= 10
                ):
                    raise ValueError("Use integer seeds and 2–10 shops")
                survey, style = recipe(
                    seed=item["seed"], count=item["count"], frontage=span
                )
                if "market_seed" in item:
                    curate(survey, style, index * 2 + side, item["market_seed"])
                receipts[name] = dict(origin="generated", seed=item["seed"])
            if "market_seed" in item:
                survey["public_space"] = dict(market_seed=item["market_seed"])
            validate(survey, style)
            rows[name] = (survey, style)
            cells.append(
                dict(
                    id=name,
                    pair=index,
                    opposite=bool(side),
                    x=round(start + span * side, 3),
                    y=-side * WIDTH,
                )
            )
        start = round(start + span + CROSS, 3)
    plan = dict(
        blocks=len(spans),
        seed=0,
        runs=spans,
        width=WIDTH,
        cells=cells,
        frontages=receipts,
        source=sha256_file(spec),
    )
    check_grid(plan)
    return plan, rows


def author(spec: Path, directory: Path):
    grid, rows = collect(spec)
    existing = directory / "layout.json"
    if existing.exists():
        if json.loads(existing.read_text()) != grid:
            raise ValueError(
                "Reference inputs changed. Preserve the existing layout in a separate edition."
            )
        for cell, values in rows.items():
            current = [
                json.loads((directory / cell / key).read_text())
                for key in ("layout.json", "style.json")
            ]
            if fingerprint(current) != fingerprint(values):
                raise ValueError(
                    f"Local row {cell} changed. Build the new inputs in a different directory."
                )
        return grid
    if any((directory / name).exists() for name in rows):
        raise FileExistsError("Keep partially authored inputs. Use another output.")
    for name, (survey, style) in rows.items():
        atomic_write_json(directory / name / "layout.json", survey)
        atomic_write_json(directory / name / "style.json", style)
    atomic_write_json(existing, grid)
    return grid
