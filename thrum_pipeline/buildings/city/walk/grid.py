"""Rasterise a room-scale collision field from exported glTF triangles.

XY is the pavement plane. One field spans both rows at street level. A separate
field per upper floor meets the next field on the return stair's half landing.
Only the stairs use an analytical walking surface. Walls, furniture, door stops
and glazing come from the runtime GLB with door leaves placed at their open stops.
"""

from dataclasses import dataclass
from math import cos, sin, radians
from pathlib import Path
import cv2
import numpy as np
from ....verify.glb_audit import parse_glb_chunks
from ....receipts import sha256_file
from ..addresses import read
from ..cell import triangles
from ..credits import fields
from ..plan import Plan, STAIR_Y, STAIR_BACK

RADIUS = 0.26
HEIGHT = 1.88
SCALE = 40
SPACE = 22
SIDE = 4.2
LANE = 5.1


def xy(lot, x, y):
    return [lot["x"] + x * lot["sign"], lot["y"] + y * lot["sign"]]


def load(directory: Path, sign=1):
    manifest = read(directory / "street.json")
    if manifest.get("family") != "terrace" or manifest.get("quay"):
        raise ValueError("Use a straight shop-house street")
    glb = directory / "street.glb"
    if sha256_file(glb) != manifest["glb_sha256"]:
        raise ValueError("Street and receipt do not match")
    length = manifest["length"]
    other = sign < 0
    side = "S" if other else "N"
    row = dict(
        id=side,
        sign=sign,
        x=length if other else 0,
        y=-SPACE if other else 0,
        length=length,
        sha=manifest["glb_sha256"],
        **fields(manifest),
    )
    lots = []
    all_doors = {}
    for entry in manifest["lots"]:
        if entry["mode"] == "public":
            continue
        info = read(directory / entry["path"] / "building.json")
        if (
            info["glb_sha256"] != entry["glb_sha256"]
            or info["id"] != entry["id"]
            or info["mode"] != entry["mode"]
        ):
            raise ValueError("Mismatched house at " + entry["id"])
        p = Plan(info["design"], entry["offset"], entry["mode"])
        full = p.mode == "full"
        if full and (p.stairs != info["stairs"] or p.levels != info["levels"]):
            raise ValueError("Stair recipe does not match the export")
        lot = dict(
            key=side + "/" + p.id,
            id=p.id,
            x=row["x"] + sign * p.offset,
            y=row["y"],
            sign=sign,
            title=" ".join(p.lot["label"].title().split()),
            trade=p.shop_name,
            full=full,
            w=p.w,
            depth=p.depth,
            wing=p.extra,
            elbow=p.elbow,
            shop=p.shop_entry,
            home=p.shop_entry if p.through_shop else p.w - 1.033,
            levels=p.levels if full else [p.levels[0]],
            stairs=info["stairs"] if full else [],
            center=(p.stair_x + 0.06 + p.w - 0.22) * 0.5,
            start=STAIR_Y,
            back=STAIR_BACK - 0.06,
            rooms=info["rooms"] if full else [],
            lamps=info["lights"],
            doors={},
            layers=[0],
        )
        if full:
            for name, door in info["doors"].items():
                vx, vy, vz = door["origin"]
                all_doors[name] = lot
                lot["doors"][name] = dict(
                    origin=[*xy(lot, vx, vy), vz],
                    angle=radians(door["degrees"]),
                    floor=int(door["level"][1:]),
                )
        lots.append(lot)
    if not any(r["mode"] == "public" for r in manifest["lots"]):
        raise ValueError("Include the road when compiling a walkable street")
    return glb, row, lots, all_doors


def faces(record):
    glb, row, lots, doors = record
    doc, blob = parse_glb_chunks(glb)
    groups = {h["id"]: [] for h in lots}
    ext = []
    found = set()
    for name, _, attrs, ix in triangles(doc, blob):
        v = attrs["POSITION"][:, [0, 2, 1]]
        v[0:, :2] *= [row["sign"], -row["sign"]]
        v[0:, :2] += [row["x"], row["y"]]
        if name in doors:
            door = doors[name]["doors"][name]
            pivot = np.array(door["origin"][:2])
            p = v[:, :2]
            lo, hi = p.min(axis=0), p.max(axis=0)
            if name in found:
                lo = np.minimum(lo, door["lo"])
                hi = np.maximum(hi, door["hi"])
            door.update(lo=lo.tolist(), hi=hi.tolist(), mid=((lo + hi) * 0.5).tolist())
            a = door["angle"]
            p[:] = (p - pivot) @ [[cos(a), sin(a)], [-sin(a), cos(a)]] + pivot
            found.add(name)
        part = name.split(".", 1)[0]
        groups.get(part, ext).append((name, v[ix]))
    if found != doors.keys():
        raise ValueError("Missing or unrecognised hinges")
    yield None, ext
    for lot in lots:
        yield lot, groups[lot["id"]]


@dataclass
class Grid:
    bounds: tuple
    owner: str = ""
    floor: int = 0

    def __post_init__(self):
        a, b, c, d = self.bounds
        self.x = round(min(a, c) * SCALE) / SCALE
        self.y = round(min(b, d) * SCALE) / SCALE
        w, h = self.point(max(a, c), max(b, d))
        self.raw = np.zeros((h + 1, w + 1), np.uint8)
        self.zones = []

    def point(self, x, y):
        return round((x - self.x) * SCALE), round((y - self.y) * SCALE)

    def rect(self, a, b, value):
        cv2.rectangle(self.raw, self.point(*a), self.point(*b), value, -1)

    def raster(self, tri, value):
        if not len(tri):
            return
        pts = np.rint((tri[:, :, :2] - [self.x, self.y]) * SCALE).astype(np.int32)
        for t in pts:
            cv2.fillConvexPoly(self.raw, t, value)

    def project(self, tri, z):
        heights = tri[:, :, 2]
        solid = (heights.max(axis=1) > z + 0.055) & (heights.min(axis=1) < z + HEIGHT)
        self.raster(tri[solid], 0)

    def finish(self):
        self.raw[[0, -1], :] = 0
        self.raw[:, [0, -1]] = 0
        # The blocked margin is visible on the plan but cannot be walked on.
        distance = cv2.distanceTransform(self.raw, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        self.raw[self.raw != 0] = 1
        self.raw[distance >= RADIUS * SCALE] = 2

    def shaft(self, lot, level):
        """Meet the true stair mesh at the mouth, turn and exit of each flight."""
        c, start, back = lot["center"], lot["start"], lot["back"]
        run = lot["stairs"][0]["run"]

        def mark(x0, y0, x1, y1, v):
            self.rect(xy(lot, c + x0, y0), xy(lot, c + x1, y1), v)

        mark(-1.18, start - 0.01, 1.18, back, 0)
        # One traversal seam through the landing. The opposite half belongs to
        # the adjacent *floor* even though the landing has a single elevation.
        for direction in [-1, 1]:
            j = level - (direction < 0)
            if not 0 <= j < len(lot["stairs"]):
                continue
            mark(
                direction * 0.44, start - 0.34, direction * 0.872, start + run + 0.49, 2
            )
            mark(0, start + run + 0.31, direction * 0.872, back - 0.32, 2)
        self.zones.append([lot["key"], level])

    def info(self):
        h, w = self.raw.shape
        return dict(
            x=self.x,
            y=self.y,
            nx=w,
            ny=h,
            owner=self.owner,
            floor=self.floor,
            zones=self.zones,
        )


def build(records):
    rows = [r[1] for r in records]
    lots = [house for r in records for house in r[2]]
    length = rows[0]["length"]
    if any(row["length"] != length for row in rows):
        raise ValueError("Street lengths must match")
    full = [h for h in lots if h["full"]]
    if not full:
        raise ValueError("Add at least one furnished address with --full")
    rear = [
        round(max((h["depth"] + h["wing"] for h in r[2])) + LANE, 2) for r in records
    ]
    bounds = [
        -SIDE,
        -SPACE - rear[1] if len(rows) > 1 else -SPACE / 2,
        length + SIDE,
        rear[0],
    ]
    ground = Grid(bounds)
    ground.raw.fill(1)
    maps = [ground]
    for record in records:
        for house, parts in faces(record):
            tri = np.concatenate([t for _, t in parts])
            if not house:
                ground.project(tri, 0)
                continue
            ground.project(tri, house["levels"][0])
            if not house["full"]:
                # A hollow exterior may omit a slab or entrance leaf altogether.
                for w, depth in [
                    (house["w"], house["depth"]),
                    (house["elbow"], house["depth"] + house["wing"]),
                ]:
                    ground.rect(xy(house, 0, 0), xy(house, w, depth), 0)
                continue
            support = np.concatenate(
                [t for name, t in parts if name.endswith((".Slab", ".Portals"))]
            )
            for i, z in enumerate(house["levels"][1:], 1):
                level = Grid(
                    (
                        *xy(house, -0.1, -0.1),
                        *xy(
                            house,
                            house["w"] + 0.1,
                            house["depth"] + house["wing"] + 0.1,
                        ),
                    ),
                    house["key"],
                    i,
                )
                floor = (abs(support[:, :, 2] - z) < 0.00025).all(1)
                level.raster(support[floor], 1)
                level.project(tri, z)
                house["layers"].append(len(maps))
                maps.append(level)
    for m in maps:
        m.finish()
    for lot in full:
        for k, index in enumerate(lot["layers"]):
            maps[index].shaft(lot, k)
    return dict(
        radius=RADIUS,
        height=HEIGHT,
        scale=SCALE,
        length=length,
        bounds=bounds,
        rows=rows,
        lots=lots,
        grids=[m.info() for m in maps],
    ), maps
