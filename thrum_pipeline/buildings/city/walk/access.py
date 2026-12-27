"""Confirm reachability in the navigation fields and write diagnostic views."""

from collections import defaultdict, deque
import cv2
import numpy as np
from .grid import xy


def inspect(data, maps, out=None):
    nodes = defaultdict(set)
    regions = []
    for index, m in enumerate(maps):
        _, cells = cv2.connectedComponents(
            (m.raw == 2).astype(np.uint8), connectivity=4
        )
        regions.append(cells)

    def region(index, x, y):
        a, b = maps[index].point(x, y)
        return index, int(regions[index][b, a])

    def at(lot, f, x, y):
        return region(lot["layers"][f], *xy(lot, x, y))

    def connect(a, b):
        if not (a[1] and b[1]):
            return
        nodes[a].add(b)
        nodes[b].add(a)

    for lot in data["lots"]:
        for i, flight in enumerate(lot["stairs"]):
            c, y = lot["center"], lot["start"] + flight["run"] + 0.55
            connect(at(lot, i, c + 0.235, y), at(lot, i + 1, c - 0.235, y))
    outside = region(0, -2, -4)
    seen = {outside}
    todo = deque([outside])
    while todo:
        for b in nodes[todo.popleft()]:
            if b not in seen:
                todo.append(b)
                seen.add(b)
    errors = []
    count = defaultdict(int)

    def check(kind, key, r, ok=True):
        count[kind] += 1
        if bool(r[1] and r in seen) != ok:
            errors.append([kind, key, list(r)])

    check("streets", "west", outside)
    check("streets", "east", region(0, data["length"] + 2, -4))
    for house in data["lots"]:
        label = house["key"]
        check(
            "backs",
            label,
            at(house, 0, house["w"] * 0.5, house["depth"] + house["wing"] + 2.2),
        )
        if not house["full"]:
            check("shells", label, at(house, 0, house["w"] * 0.5, 2), False)
            continue
        for room in house["rooms"]:
            i = int(room["level"][1:])
            check(
                "rooms", label + " / " + room["name"], at(house, i, *room["target"][:2])
            )
        for i, flight in enumerate(house["stairs"]):
            c, y = house["center"], house["start"] + flight["run"] + 0.55
            for j, dx in [(i, 0.62), (i + 1, -0.62)]:
                check("flights", label, at(house, j, c + dx, y))
        # The front plane stays impassable even if a glass material is almost invisible.
        check("fronts", label, at(house, 0, house["w"] - 0.087, 0), False)
    if out:
        for index, m in enumerate(maps):
            if index > 0 and m.floor != 1:
                continue
            img = np.array([[45, 39, 32], [96, 108, 112], [198, 211, 217]], np.uint8)[
                m.raw
            ]
            for i, region_id in seen:
                if i == index:
                    img[regions[i] == region_id] = [168, 185, 101]
            for lot in data["lots"]:
                for room in lot["rooms"]:
                    if lot["layers"][int(room["level"][1:])] != index:
                        continue
                    p = m.point(*xy(lot, *room["target"][:2]))
                    cv2.circle(img, p, 6, (210, 246, 255), -1)
            cv2.imwrite(str(out / f"map{index}.png"), img[::-1])
    return dict(passed=not errors, checks=dict(count), errors=errors)
