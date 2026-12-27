"""An artist supplies intent, a scale and a target use. Images supply the observations."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from ..contract import assert_not_holdout
from ..buildings.city.plan import Plan
from ..buildings.city.shopfit import validate as validate_extras


@dataclass(frozen=True)
class View:
    name: str
    role: str
    prompt: str
    inputs: tuple[str, ...] = ()
    aspect: str = "2:3"
    resolution: str = "2K"


def load(path: Path):
    return validate(json.loads(path.read_text(encoding="utf-8")))


def defaults(b):
    # A fallback is explicit in the fit record. Never count defaults as observations.
    width = b["frontage_m"]
    bays = b["bays"]
    rows = []
    for i in range(b["storeys"] - 1):
        rows.append(
            [
                [
                    round(width * (j + 0.5) / bays, 3),
                    round(4.84 + 2.96 * i, 3),
                    round(min(1.22, width / bays * 0.49), 3),
                    round(1.731 - 0.118 * i, 3),
                ]
                for j in range(bays)
            ]
        )
    return rows


def style(b):
    return {
        k: b[k] for k in ("finish", "paint", "shop", "label", "extras") if k in b
    } | {"depth": b.get("depth_m", 12), "wing": b.get("wing_m", 3.9)}


def validate(b):
    if not isinstance(b, dict) or b.get("kind") != "terrace":
        raise ValueError("This building recipe expects kind terrace")
    required = set(
        "id kind concept coverage frontage_m storeys bays shop label finish paint".split()
    )
    allowed = required | {"seed", "depth_m", "wing_m", "details", "extras"}
    if missing := required - b.keys():
        raise ValueError("Missing fields " + str(sorted(missing)))
    if unknown := b.keys() - allowed:
        raise ValueError("Unknown fields " + str(sorted(unknown)))
    if not isinstance(b["id"], str) or not re.fullmatch(
        r"[a-z][a-z0-9_-]{0,18}", b["id"]
    ):
        raise ValueError("Use a short lowercase asset ID")
    assert_not_holdout(b["id"])
    if not isinstance(b["concept"], str) or not b["concept"].strip():
        raise ValueError("Supply the concept in words, even when attaching an image")
    if b["coverage"] not in ("street", "walk"):
        raise ValueError("Choose street or walk coverage")
    for k in ["frontage_m", "depth_m", "wing_m"]:
        if k in b and (
            type(b[k]) not in (int, float) or not math.isfinite(b[k]) or b[k] <= 0
        ):
            raise ValueError(f"{k} must be a positive distance in metres")
    if (
        type(b.get("seed", 0)) is not int
        or type(b["storeys"]) is not int
        or b["storeys"] not in (3, 4)
        or type(b["bays"]) is not int
        or b["bays"] not in (2, 3)
    ):
        raise ValueError(
            "Use an integer seed, three or four storeys and two or three upper bays"
        )
    details = b.get("details", [])
    if (
        not isinstance(details, list)
        or any(t not in ("bindings", "textile") for t in details)
        or len(set(details)) != len(details)
    ):
        raise ValueError("Supported close views are bindings and textile")
    if details and b["coverage"] != "walk":
        raise ValueError("Choose walk coverage for close interior studies")
    if "bindings" in details and b["shop"] != "Books":
        raise ValueError("The bindings detail is for the bookshop")
    p = Plan(
        {"id": b["id"], "width": b["frontage_m"], "floors": defaults(b), **style(b)},
        0,
        "full" if b["coverage"] == "walk" else "shell",
    )
    p.validate()
    validate_extras(p.lot)
    return b


def schedule(b):
    entry = {
        "Books": "one glazed shop door on the far LEFT, one broad central display window, a separate solid dark residential door on the far RIGHT",
        "Tea": "one glazed door on the far LEFT, one broad display window on its right",
    }.get(b["shop"], "one central glazed shop door between two display windows")
    constraints = f"""The subject is one attached English shop house, {b["frontage_m"]} metres across, exactly {b["storeys"]} storeys in total. The ground level has a four-metre tall painted wooden shopfront with {entry}. A single horizontal fascia reads “{b["label"]}”.
Above the shop there are exactly {b["storeys"] - 1} residential levels, each with {b["bays"]} separate evenly spaced tall rectangular white-framed sash windows set in masonry, in vertical alignment. No dormers, bays or balconies. The ridge runs parallel to the street. No added writing, people, brands, parked vehicles or trees."""
    yield View(
        "concept",
        "design",
        f"""Create a highly realistic, original architectural reference photograph. {b["concept"]}
{constraints}
An eye-level view from slightly across the street to the left, looking back to the right in soft maritime morning light. Straight verticals. The subject dominates with a narrow glimpse of attached neighbouring properties. Include the whole building from pavement to chimney tops, all edges visible and unobstructed. Natural material detail, absolutely photographic, no computer graphics or illustration.""",
    )
    yield View(
        "front",
        "fit",
        f"""Return a single rectified FRONT architectural survey photograph of the attached subject, isolated precisely at its party wall edges. Retain the design, materials and colours. {constraints}
Exact parallel projection, no side wall, absolutely no perspective or convergence. White background, isolate ONLY this one building from the foot of the facade to chimney pots. No pavement, neighbours, ground shadow or sky. Leave a small even white border around the building. Keep features straight and axis aligned. Face all surfaces with even, low-contrast diffuse light. Dark window glass with a visible cream frame. Show the real texture, weathering and joints without cast shadows. No annotations.""",
        ("concept",),
    )
    yield View(
        "reverse",
        "holdout",
        f"""Photograph this exact building from the opposite end of the street, looking from the RIGHT towards the left at an angle of about 35 degrees off axis. Preserve every detail of this address. {constraints}
Soft late afternoon sun catching relief and the glass. Show the whole facade and roof from a few metres above the pavement, straight verticals. A little of the attached neighbours at either edge. A real location photograph, one continuous view.""",
        ("concept",),
    )
    if b["coverage"] == "walk":
        yield View(
            "room",
            "interior",
            f"""Move through the glazed entrance into the shop in this photograph. One documentary photograph at eye height of the interior of this shop, looking toward the counter with an aisle past it on the left. {b["concept"]}
A narrow shop, {b["frontage_m"]} m wide and 4 m high. Real material grain and a few objects in use. Indirect daylight through the windows and warm pendant lamps. No people, no readable brands, no montage. Keep the scale human.""",
            ("concept",),
            "3:2",
        )
    if "bindings" in b.get("details", []):
        yield View(
            "bindings",
            "material",
            """From this bookshop, make one single photographic scan of a closely-packed row of assorted authentic early 20th century book spines. Fill the entire wide rectangular image edge to edge with eleven to fifteen COMPLETE upright bindings of slightly different widths, touching edge to edge. Crop precisely at the top and bottom of the spines. Nothing else visible, no shelf, no exposed book covers, no surrounding margins. Parallel projection, level, no leaning. Old finely tooled worn cloth, calf and morocco leather, rubbed gold leaf, varied real raised bands, a few printed paper labels, original fictitious natural history and literature titles, varied earth colours, some plain spines. Extremely crisp photographic material detail. Even polarization and diffuse light, neutral colour, no directional shadows or specular glare. Preserve grime, abrasions and patina.""",
            ("room",),
            "21:9",
        )
    if "textile" in b.get("details", []):
        yield View(
            "textile",
            "material",
            """Based on the period, craft and colours of this shop, supply one exquisite flat front-facing fabric panel for a cushion in the living quarters above. Hand-embroidered Arts and Crafts birds and curling vine leaves in russet, dark blue-green and muted antique gold on natural linen. A dense central field framed in a narrow woven border. A macro textile scan, absolutely flat and edge to edge, perfectly straight on. No object or background, no folds, no shadows, no glare. Extremely detailed individual fibres and slight irregularities, no text.""",
            ("room",),
            "1:1",
        )
