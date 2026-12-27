"""Re-use the detailed mesh clearance test along all four sides of a block."""

from time import perf_counter
import cv2
import numpy as np
from .crossing import PITCH, RUN, SIDE, STRIP, WIDTH
from .quarter import place
from .walkways import evidence, coords, clearance, RADIUS, HEIGHT, PPM, PAD
from ...receipts import atomic_write_json, sha256_file

MINIMUM = RADIUS + 1 / PPM


def check_segment(distances, a, b):
    x, z = coords(*a)
    u, v = coords(*b)
    if x != u and z != v:
        raise ValueError("Check the bend at this vertex")
    lo, hi = sorted((x, u))
    top, bottom = sorted((z, v))
    if min(lo, top) < 0 or hi >= distances.shape[1] or bottom >= distances.shape[0]:
        raise ValueError("Route outside the checked pavement")
    return round(float(distances[top : bottom + 1, lo : hi + 1].min()), 5)


def checked(templates, files):
    w, h = coords(SIDE + PAD, WIDTH)
    road = np.zeros((h + 1, w + 1), np.uint8)
    obstacle = np.zeros_like(road)

    def at(x):
        return dict(x=x, y=0, opposite=False, id="row")

    # Crossing and kerb are shared by every side, with the same orientation.
    evidence(files["corner"], road, obstacle, at(RUN))
    for x in (-WIDTH, SIDE):
        evidence(files["cross"], road, obstacle, at(x))
    cross = [-STRIP, SIDE + STRIP]
    junction = clearance(road, obstacle, cross)
    across = min(check_segment(junction, (x, STRIP), (x, WIDTH - STRIP)) for x in cross)
    if across < MINIMUM:
        raise ValueError("Crosswalk obstruction")
    checks = {}
    for key, source in templates.items():
        ground, solid = road.copy(), obstacle.copy()
        positions = evidence(files[source["street"]], ground, solid, at(0.0))
        distances = clearance(ground, solid, cross)
        radius = check_segment(distances, (-STRIP, STRIP), (SIDE + STRIP, STRIP))
        entries = {}
        for lot in source["lots"]:
            for role, (x, z) in lot["approaches"].items():
                actual = positions[("row/" + lot["lot"], role)]
                if abs(x - actual) > 1 / PPM:
                    raise ValueError("Entrance differs from the exported door")
                entries[lot["lot"] + "." + role] = check_segment(
                    distances, (x, z), (x, STRIP)
                )
        if min(radius, *entries.values()) < MINIMUM:
            raise ValueError(
                f"{key} has a blocked pavement route at {radius} m, approaches {entries}"
            )
        checks[key] = dict(strip=radius, entries=entries)
    return checks, across


def stitch(tiles, addresses, checks, across):
    nodes, edges = {}, []
    byrow = {}
    for name, item in addresses.items():
        byrow.setdefault(item["row"], []).append((name, item))

    def connect(a, b, kind, radius):
        s, t = nodes[a]["xz_m"], nodes[b]["xz_m"]
        if (s[0] != t[0] and s[1] != t[1]) or radius < MINIMUM:
            raise ValueError("Invalid walking link")
        length = abs(s[0] - t[0]) + abs(s[1] - t[1])
        edges.append(
            dict(
                endpoints=[a, b],
                length_m=round(length, 4),
                clearance_m=radius,
                kind=kind,
            )
        )

    corners = {}
    for r in tiles["rows"]:
        metric = checks[r["template"]]
        points = []
        for x in (-STRIP, SIDE + STRIP):
            xz = place(r, x, STRIP)
            corner = corners.setdefault(tuple(xz), "bend." + str(len(corners)))
            nodes[corner] = dict(kind="corner", xz_m=xz)
            points.append((x, corner))
        for name, lot in byrow[r["id"]]:
            for role, position in lot["approach_xz_m"].items():
                x = position[0] - r["x"] if r["r"] % 2 == 0 else position[1] - r["z"]
                x = abs(x)
                approach = name + "." + role
                elbow = approach + ".turn"
                nodes[approach] = dict(kind=role, address=name, xz_m=position)
                nodes[elbow] = dict(kind="turn", xz_m=place(r, x, STRIP))
                points.append((x, elbow))
                connect(
                    approach,
                    elbow,
                    "approach",
                    metric["entries"][approach.rsplit("/", 1)[1]],
                )
        points.sort()
        for (_, a), (_, b) in zip(points, points[1:]):
            connect(a, b, "pavement", metric["strip"])
    if len(corners) != tiles["blocks"] * 4:
        raise ValueError("Unjoined corners")
    for (x, z), key in corners.items():
        for dx, dz in ((WIDTH - 2 * STRIP, 0), (0, WIDTH - 2 * STRIP)):
            if other := corners.get((x + dx, z + dz)):
                connect(key, other, "crossing", across)
    if sum(e["kind"] == "crossing" for e in edges) != 4 * tiles["side"] * (
        tiles["side"] - 1
    ):
        raise ValueError("Missing connection between blocks")
    return nodes, edges


def diagram(path, tiles, addresses, nodes, edges):
    scale = min(8, 2800 / tiles["span_m"])
    n = round(scale * tiles["span_m"]) + 1
    image = np.full((n, n, 3), (227, 232, 230), np.uint8)

    def dot(p):
        return tuple(round((c + WIDTH) * scale) for c in p)

    for i in range(tiles["side"]):
        for j in range(tiles["side"]):
            x, z = PITCH * i, PITCH * j
            cv2.rectangle(
                image, dot((x, z)), dot((x + SIDE, z + SIDE)), (198, 213, 185), -1
            )
            cv2.putText(
                image,
                f"{i + 1:02}.{j + 1:02}",
                dot((x + SIDE * 0.39, z + SIDE * 0.52)),
                cv2.FONT_HERSHEY_DUPLEX,
                0.094 * scale,
                (62, 89, 47),
                1,
                cv2.LINE_AA,
            )
    for k, item in addresses.items():
        polygon = np.array([dot(p) for p in item["footprint_xz_m"]], np.int32)
        cv2.fillPoly(
            image, [polygon], (124, 155, 177) if item["storeys"] == 3 else (77, 98, 133)
        )
        cv2.polylines(image, [polygon], True, (249, 249, 249), 1, cv2.LINE_AA)
    for e in edges:
        a, b = [dot(nodes[k]["xz_m"]) for k in e["endpoints"]]
        cv2.line(
            image,
            a,
            b,
            (42, 75, 188) if e["kind"] == "crossing" else (87, 94, 5),
            max(1, round(scale * 0.41)),
            cv2.LINE_AA,
        )
    for node in nodes.values():
        if node["kind"] in ("shop", "home"):
            cv2.circle(
                image,
                dot(node["xz_m"]),
                max(1, round(scale * 0.62)),
                (35, 51, 37) if node["kind"] == "shop" else (90, 111, 225),
                -1,
                cv2.LINE_AA,
            )
    cv2.imwrite(str(path), image)


def inspect(directory, tiles, templates, files, addresses):
    start = perf_counter()
    checks, across = checked(templates, files)
    nodes, edges = stitch(tiles, addresses, checks, across)
    result = dict(
        passed=True,
        nodes=nodes,
        edges=edges,
        ppm=PPM,
        height_m=HEIGHT,
        radius_m=RADIUS,
        clearance_m=min(e["clearance_m"] for e in edges),
        plan=sha256_file(directory / "plan.json"),
        source={
            k: sha256_file(v)
            for k, v in files.items()
            if k.endswith(".street") or k in ("cross", "corner")
        },
        lots=len(addresses),
        doors=sum(n["kind"] in ("shop", "home") for n in nodes.values()),
        seconds=round(perf_counter() - start, 3),
    )
    atomic_write_json(directory / "pavement.json", result)
    diagram(directory / "pavement.png", tiles, addresses, nodes, edges)
    print(
        "Sidewalks",
        len(addresses),
        "shops",
        result["doors"],
        "approaches",
        len(edges),
        "links",
        result["clearance_m"],
        "minimum",
        flush=True,
    )
