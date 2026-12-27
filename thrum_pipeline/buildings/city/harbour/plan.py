"""Variable-width merchant houses. Validate all openings before building any mesh."""

from math import isfinite
import re
from ..plan import Plan


MIN_CANAL_WIDTH = 2.6


class House(Plan):
    @property
    def canal(self):
        return "crown" in self.lot

    @property
    def georgian(self):
        return self.lot.get("kit") == "georgian"

    @property
    def height(self):
        return self.lot["eave"]

    @property
    def rise(self):
        if self.georgian:
            return round(min(2.62, 0.168 * self.depth), 3)
        if self.canal:
            peak = (self.lot.get("gable") or {}).get("apex", self.height + 4)
            return round(
                min(3.92, 0.61 * self.w, max(1.05, peak - self.height - 0.52)), 3
            )
        return round(max(3.28, min(4.72, 0.319 * self.depth)), 3)

    @property
    def top(self):
        if self.georgian:
            return self.height + self.rise + 1.79
        return max(
            self.height + self.rise + 0.25,
            (self.lot.get("gable") or {}).get("apex", 0) + 0.16,
        )

    @property
    def polygon(self):
        return [[0, 0], [self.w, 0], [self.w, self.depth], [0, self.depth]]

    @property
    def course(self):
        return min(4.35, round(min(v[1] for v in self.lot["floors"][0]) - 0.36, 3))

    @property
    def wall(self):
        if self.canal:
            return ("Bond." if self.lot["coat"] == "brick" else "Lime.") + self.lot[
                "wall"
            ]
        return "Lime." + self.lot["wall"]

    @property
    def first(self):
        return self.lot["floors"][0]

    @property
    def front(self):
        return dict(Inn="Mahogany", Bistro="Navy", Cafe="Pine", Baker="Ink")[
            self.lot["trade"]
        ]

    @property
    def index(self):
        return sum((n + 9) * ord(c) for n, c in enumerate(self.id))

    @property
    def entrance(self):
        if self.canal:
            return self.lot["door"]
        return (
            -1
            if self.index % 3 == 0
            else 0
            if self.index % 3 == 1
            else len(self.first) // 2
        )

    def validate(self):
        a = self.lot
        if (
            not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,18}", self.id)
            or self.id == "Road"
        ):
            raise ValueError("Invalid harbour lot ID")
        if (
            not (MIN_CANAL_WIDTH if self.canal else 3.4) <= self.w <= 22
            or not 8 <= self.depth <= 18
            or not 5.38 <= self.height <= (25 if self.canal else 22)
        ):
            raise ValueError(f"{self.id} needs revised dimensions")
        if (
            not re.fullmatch(r"[0-9a-f]{6}", a["wall"])
            or a["frame"] not in ("Ink", "Ivory")
            or a["trade"] not in ("Inn", "Bistro", "Baker", "Cafe")
            or not re.fullmatch(r"[A-Za-z0-9 &'.-]{1,48}", a["label"])
            or not a["label"].strip()
        ):
            raise ValueError("Check the paint, trade and sign")
        floors = a["floors"]
        if not 1 <= len(floors) <= 5 or not 2 <= len(floors[0]) <= 12:
            raise ValueError("Check upper floors")
        last = 3.45
        for row in floors:
            if not (1 <= len(row) <= 12) or (
                not self.canal and len(row) != len(floors[0])
            ):
                raise ValueError("Resolve the missing bays before compilation")
            edge = 0.123
            for x, z, w, h in row:
                if not (
                    0.45 <= w <= 2.4
                    and 0.77 <= h <= (3.85 if self.canal else 2.8)
                    and x - w / 2 >= edge
                    and x + w / 2 <= self.w - 0.123
                    and last + 0.16 < z < z + h < self.height - 0.17
                ):
                    raise ValueError(f"Check the window near {x} on {self.id}")
                edge = x + w / 2 + 0.116
            last = max(z + h for x, z, w, h in row)
        centres = [v[0] for v in self.first]
        if (
            min(
                centres[0] * 2,
                (self.w - centres[-1]) * 2,
                *(b - a for a, b in zip(centres, centres[1:])),
            )
            < 1.10
        ):
            raise ValueError("Insufficient space for a ground bay")
        if self.georgian:
            if (
                not self.canal
                or a["crown"] != "cornice"
                or a["attic"]
                or self.w < 3.6
                or min(v[1] for v in self.first) < 4.03
                or min(
                    centres[0] * 2,
                    (self.w - centres[-1]) * 2,
                    *(b - a for a, b in zip(centres, centres[1:])),
                )
                < 1.59
                or type(a["stoop"]) is not int
                or a["stoop"] > 5
            ):
                raise ValueError(
                    f"{self.id} needs a level cornice, 1–5 steps, a 4.03 m sill and 1.59 m ground bays"
                )
        if self.canal:
            if (
                a["crown"]
                not in ("cornice", "steps", "neck", "bell", "peak", "pediment")
                or (a["crown"] == "cornice") != (not a.get("gable"))
                or a["dormers"]
                or type(a["door"]) is not int
                or not 0 <= a["door"] < len(centres)
                or type(a["stoop"]) is not int
                or not 1 <= a["stoop"] <= 7
                or a["coat"] not in ("brick", "plaster")
                or a["flowers"] not in ("none", "single", "row")
            ):
                raise ValueError(
                    f"{self.id} needs a supported roof, door, steps and wall finish"
                )
        prev = -1
        for x in a["dormers"]:
            if not (0.78 < x < self.w - 0.78 and x - prev >= 1.64):
                raise ValueError("Overlapping dormer")
            prev = x
        cap = a.get("gable")
        if cap:
            x, w, z = cap["center"], cap["span"], cap["apex"]
            if self.canal:
                if not (
                    x - w / 2 >= 0.012
                    and x + w / 2 <= self.w - 0.012
                    and self.height + 0.69 < z <= self.height + 6.6
                    and w >= 2.44
                ):
                    raise ValueError(f"{self.id} needs a revised crown")
            elif not (
                x - w / 2 > 0.05
                and x + w / 2 < self.w - 0.05
                and self.height + 2.7 < z <= self.height + 6.6
                and w >= 3.2
                and not a["dormers"]
            ):
                raise ValueError("Review gable dimensions")
        if box := a.get("attic"):
            if not cap:
                raise ValueError("An attic needs a gable")
            u, v, b, h = box
            allowance = w * 0.5 * (z - v - h) / (z - self.height)
            if self.canal:
                if a["crown"] in ("neck", "bell", "pediment", "steps"):
                    allowance = w * 0.215
                if a["crown"] == "peak" and z - v - h < 1.6:
                    raise ValueError("Check sash clearance in the peak")
            if not (
                0.45 <= b <= 1.9
                and 0.7 <= h <= 2.5
                and abs(u - x) + b * 0.5 + 0.14 < allowance
                and v >= self.height + 0.13
                and v + h + 1.21 < z
            ):
                raise ValueError("Attic exceeds gable")


def plans(survey, style, full=()):
    if full:
        raise ValueError("Harbour houses currently provide exterior shells")
    if (
        survey.get("issues")
        or len(survey["lots"]) != survey.get("count", len(survey["lots"]))
        or not survey["lots"]
    ):
        raise ValueError("Review all unresolved lots before assembling this row")
    kit = style.get("kit")
    if kit not in (None, "georgian"):
        raise ValueError("Unknown harbour house kit")
    out = []
    offset = 0
    divisions = [0]
    for data, look in zip(survey["lots"], style["lots"], strict=True):
        if (
            not {"width", "eave", "id", "floors"}
            <= set(data)
            <= {"width", "eave", "id", "floors", "gable", "attic", "dormers", "crown"}
        ):
            raise ValueError("Check harbour layout fields")
        keys = {"label", "trade", "depth", "frame", "wall"}
        if "crown" in data:
            keys.update({"coat", "flowers", "door", "stoop"})
        if set(look) != keys:
            raise ValueError("Set the trade, depth, paint, frames and label")
        shape = dict(gable=None, attic=None, dormers=[]) | data
        if kit:
            shape["kit"] = kit
        lot = House(
            dict(**shape, **look, family="harbour", finish="Stucco"), offset, "shell"
        )
        lot.validate()
        out.append(lot)
        offset = round(offset + lot.w, 3)
        divisions.append(offset)
    if any(p.canal for p in out) and not all(p.canal for p in out):
        raise ValueError("Use one quay treatment per row")
    if "cuts" in survey and (
        len(survey["cuts"]) != len(divisions)
        or any(not abs(x - y) <= 0.0021 for x, y in zip(survey["cuts"], divisions))
    ):
        raise ValueError("Lot widths disagree with party walls")
    if (
        len(set(p.id for p in out)) != len(out)
        or not isfinite(survey["length"])
        or abs(offset - survey["length"]) > 0.002
    ):
        raise ValueError("Inconsistent harbour frontage")
    return out
