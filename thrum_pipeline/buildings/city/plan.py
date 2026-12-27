"""Compile a measured row and art direction into independent local lot plans."""

import math
import re
from dataclasses import dataclass

RUN = 2.7
STAIR_Y = 4.74
STAIR_BACK = 8.72
LANDING = 1.16
STAIR_WIDTH = 2.46
FLOOR = 0.12
SLAB = 0.19


@dataclass(frozen=True)
class Plan:
    lot: dict
    offset: float
    mode: str

    @property
    def w(self):
        return self.lot["width"]

    @property
    def depth(self):
        return self.lot.get("depth", 11.8)

    @property
    def levels(self):
        # Shared vertical datums maintain a clear band between adjacent window heads.
        return [FLOOR] + [
            round(
                min(z for _, z, _, _ in row)
                - self.lot.get("front", {}).get("sill_m", 0.85),
                3,
            )
            for row in self.lot["floors"]
        ]

    @property
    def height(self):
        roof = round(max(z + h for _, z, _, h in self.lot["floors"][-1]) + 0.93, 3)
        if "front" in self.lot:
            return max(roof, round(self.levels[-1] + 2.68, 3))
        return roof

    @property
    def extra(self):
        return self.lot.get("wing", 3.9)

    @property
    def elbow(self):
        return round(0.63 * self.w, 3)

    @property
    def polygon(self):
        w, d = self.w, self.depth
        return [
            [0, 0],
            [w, 0],
            [w, d],
            [self.elbow, d],
            [self.elbow, d + self.extra],
            [0, d + self.extra],
        ]

    @property
    def stair_x(self):
        return self.w - STAIR_WIDTH - 0.22

    @property
    def inner(self):
        return self.stair_x - 1.42

    @property
    def id(self):
        return self.lot["id"]

    @property
    def shop_name(self):
        if "barber" in self.lot.get("extras", ()):
            return "Barbershop"
        return {
            "Books": "Bookshop",
            "Tea": "Tea room",
            "General": "General store",
            "Produce": "Greengrocer",
            "Bakery": "Bakery",
            "Draper": "Drapery",
        }[self.lot["shop"]]

    @property
    def through_shop(self):
        """Where the existing public entrance must also lead to the stair lobby."""
        return self.lot["shop"] != "Books"

    @property
    def shop_entry(self):
        # Centres of the actual piers in facade.shop, in local metres.
        return {"Books": 0.90, "Tea": 0.955}.get(self.lot["shop"], self.w / 2)

    @property
    def side_lobby(self):
        # Deep display bays occupy both sides of the entry passage. Turn into
        # the long wall of the stair instead of walking through a display.
        return 3.35 if "barber" in self.lot.get("extras", ()) else None

    @property
    def stairs(self):
        result = []
        for i, (z, top) in enumerate(zip(self.levels, self.levels[1:])):
            n = math.ceil((top - z) / 0.38)
            result.append(
                dict(
                    floor=i,
                    from_m=z,
                    to_m=top,
                    risers=2 * n,
                    rise=(top - z) / (2 * n),
                    going=RUN / (n - 1),
                    run=RUN,
                )
            )
        return result

    def validate(self):
        profile = self.lot.get("front", {})
        if (
            not isinstance(profile, dict)
            or set(profile) - {"joinery", "stacks", "sill_m"}
            or type(profile.get("sill_m", 0.85)) not in (int, float)
            or not 0.44 <= profile.get("sill_m", 0.85) <= 1.05
            or type(profile.get("stacks", 1)) is not int
            or profile.get("stacks", 1) not in (1, 2)
            or profile.get("joinery", [3, 4])
            not in [[x, y] for x in (1, 2, 3) for y in (2, 4)]
            or any(type(i) is not int for i in profile.get("joinery", []))
        ):
            raise ValueError("Check front sash divisions or chimney count")
        if (
            not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,18}", self.id)
            or self.id == "Road"
        ):
            raise ValueError("Invalid lot ID")
        if self.lot.get("shop") not in {
            "Books",
            "Tea",
            "Bakery",
            "General",
            "Draper",
            "Produce",
        }:
            raise ValueError("Unknown shop kit")
        if self.lot.get("paint") not in {
            "Olive",
            "Claret",
            "Marine",
            "Plum",
            "Navy",
            "Pine",
        }:
            raise ValueError("Unknown shop paint")
        if (
            not isinstance(self.lot.get("dormers", 0), int)
            or not 0 <= self.lot.get("dormers", 0) <= 3
        ):
            raise ValueError("Unsupported dormer count")
        if (
            not re.fullmatch(r"[A-Za-z0-9 &'.-]{1,48}", self.lot["label"])
            or not self.lot["label"].strip()
        ):
            raise ValueError("Use a short shop sign in the built-in Latin font")
        if self.mode not in ("shell", "full") or self.lot["finish"] not in (
            "Cream",
            "BrownBrick",
            "Brick",
            "Mint",
            "Bath",
            "Peach",
        ):
            raise ValueError("Unknown building mode or finish")
        if (
            not 5.3 <= self.w <= 11
            or not 11.5 <= self.depth <= 18
            or not 2.8 <= self.extra <= 6
        ):
            raise ValueError("Check frontage, rear return or depth")
        if self.mode == "full":
            if self.w < 6.7:
                raise ValueError("An enterable lot needs at least 6.7 m of frontage")
            if "shutter" in self.lot.get("extras", ()):
                raise ValueError("A closed shutter blocks the only shop entrance")
        if any(
            not row
            or any(len(box) != 4 or not all(map(math.isfinite, box)) for box in row)
            for row in self.lot["floors"]
        ):
            raise ValueError("Empty storey or invalid window")
        if (
            len(self.levels) not in (3, 4)
            or not (3.50 if "sill_m" in profile else 3.8) <= self.levels[1] <= 4.63
        ):
            raise ValueError("Expected three or four storeys and a tall shop")
        for i, row in enumerate(self.lot["floors"]):
            left = 0
            limit = (self.levels[1:] + [self.height])[i + 1]
            for x, z, w, h in sorted(row):
                if (
                    min(w, h) < 0.5
                    or x - w / 2 < left + 0.32
                    or x + w / 2 > self.w - 0.32
                    or z + h > limit - 0.24
                ):
                    raise ValueError(f"{self.id} floor {i + 1}: out of bounds window")
                left = x + w / 2
        if any(b - a < 2.6 for a, b in zip(self.levels, self.levels[1:])):
            raise ValueError("Storeys must ascend with sufficient clearance")
        for stair in self.stairs:
            if (
                stair["going"] < 0.245
                or stair["run"] + STAIR_Y + LANDING > STAIR_BACK
                or stair["to_m"] - stair["from_m"] < 2.6
            ):
                raise ValueError(f"Stair clearance conflict at {self.id}")


def plans(survey, style, full=()):
    from .shopfit import validate

    if survey.get("issues") or survey.get("count", len(survey["lots"])) != len(
        survey["lots"]
    ):
        raise ValueError(
            "Incomplete survey. Resolve missing lots before placing their neighbours."
        )
    if not survey["lots"] or len(style["lots"]) != len(survey["lots"]):
        raise ValueError("One style entry per measured lot required")
    offset = 0
    result = []
    for lot, art in zip(survey["lots"], style["lots"]):
        if set(lot) != {"id", "width", "floors"}:
            raise ValueError("Specify only id, width and floors in each surveyed lot")
        if set(art) - {
            "finish",
            "paint",
            "shop",
            "label",
            "depth",
            "wing",
            "dormers",
            "corner",
            "left_corner",
            "extras",
            "front",
        }:
            raise ValueError("Unknown style override")
        if any(type(art.get(k, False)) is not bool for k in ("corner", "left_corner")):
            raise ValueError("Corner flags must be booleans")
        if art.get("left_corner") and lot != survey["lots"][0]:
            raise ValueError("A left-hand return requires an exposed left edge")
        if lot["id"] in full and (art.get("corner") or art.get("left_corner")):
            raise ValueError("The furnished shop currently needs plain party walls")
        if art.get("corner") and lot != survey["lots"][-1]:
            raise ValueError("A right-hand return requires an exposed right edge")
        plan = Plan(
            {**lot, **art}, round(offset, 3), "full" if lot["id"] in full else "shell"
        )
        plan.validate()
        validate(plan.lot)
        result.append(plan)
        offset += plan.w
    ids = {p.id for p in result}
    if set(full) - ids or len(ids) != len(result):
        raise ValueError("Missing or repeated lot ID")
    return result
