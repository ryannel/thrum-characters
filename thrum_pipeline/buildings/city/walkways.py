"""Find continuous pedestrian routes to exported shop fronts in a straight district.

This is asset-side clearance evidence. The graph is a suggestion for an engine.
It does not model moving traffic, collision responses or full 3D navigation.
"""

from pathlib import Path
import argparse
import json
from time import perf_counter
import cv2
import numpy as np
from ...receipts import atomic_write_json, sha256_file
from ...verify.glb_audit import parse_glb_chunks
from .cell import triangles
from .district import check_grid, WIDTH

PPM = 32
RADIUS = 0.28
HEIGHT = 1.94
PAD = 2.0
CROSSING = 1.275


def coords(x, z):
    return round((x + PAD) * PPM), round(z * PPM)


def world(x, z):
    return [round(x / PPM - PAD, 4), round(z / PPM, 4)]


def evidence(path, ground, solid, cell=None):
    """Project actual exported solids in the ankle to head band, in glTF XZ."""
    doc, blob = parse_glb_chunks(path)
    entries = {}
    stoops = {}
    for name, i, attrs, ix in triangles(doc, blob):
        p = attrs["POSITION"]
        if cell:
            if cell["opposite"]:
                p[:, [0, 2]] *= -1
            p[:, 0] += cell["x"]
            p[:, 2] -= cell["y"]
            if name.endswith((".ShopDoor", ".HomeDoor", ".Entry", ".Stoop")):
                lot, _, role = name.split(".")
                addr = cell["id"] + "/" + lot
                kind = "home" if role == "HomeDoor" else "shop"
                points = entries.setdefault((addr, kind), [])
                points.extend([float(p[:, 0].min()), float(p[:, 0].max())])
                if role == "Stoop":
                    # Stop on the pavement just before the nose of the lowest step.
                    # The street graph cannot provide a level route up a staircase.
                    distance = float(np.max(np.abs(p[:, 2] + cell["y"])))
                    stoops[addr, kind] = max(stoops.get((addr, kind), 0), distance)
        if p[:, 1].min() > HEIGHT or p[:, 2].max() < 0 or p[:, 2].min() > WIDTH:
            continue
        top = p[ix, 1].max(axis=1)
        bottom = p[ix, 1].min(axis=1)
        relevant = (p[ix, 2].max(axis=1) > 0) & (p[ix, 2].min(axis=1) < WIDTH)
        blockers = (bottom < HEIGHT) & (top > 0.15) & relevant
        supports = (top <= 0.145) & (bottom >= -0.15) & relevant
        if not (blockers.any() or supports.any()):
            continue
        screen = np.int32(np.rint((p[:, [0, 2]] + [PAD, 0]) * PPM))
        for mask, condition in [(solid, blockers), (ground, supports)]:
            for poly in screen[ix[condition]]:
                cv2.fillConvexPoly(mask, poly, 255)
    result = {}
    for key, v in entries.items():
        x = (min(v) + max(v)) / 2
        result[key] = (x, stoops[key]) if key in stoops else x
    return result


def load_scene(directory):
    grid = json.loads((directory / "layout.json").read_text())
    check_grid(grid)
    district = json.loads((directory / "district.json").read_text())
    if district["glb_sha256"] != sha256_file(directory / "district.glb"):
        raise ValueError("Check district manifest")
    end = district["length"]
    w, h = coords(end, WIDTH)
    ground = np.zeros((h + 1, w + int(PAD * PPM) + 1), np.uint8)
    solid = np.zeros_like(ground)
    j = directory / "junctions.glb"
    evidence(j, ground, solid)
    entries = {}
    row_sources = {}
    count = 0
    crossings = []
    for cell, info in zip(grid["cells"], district["cells"], strict=True):
        if any(cell[k] != info[k] for k in cell):
            raise ValueError("Stale grid transforms")
        if not cell["opposite"]:
            crossings.append(cell["x"] - CROSSING)
        base = (directory / info["path"]).resolve().parent
        row = json.loads((base / "street.json").read_text())
        model = base / "street.glb"
        folder = directory / cell["id"]
        if (
            row["survey"] != sha256_file(folder / "layout.json")
            or row["art_direction"] != sha256_file(folder / "style.json")
            or sha256_file(model) != row["glb_sha256"]
        ):
            raise ValueError(f"Stale street geometry at {cell['id']}")
        positions = evidence(model, ground, solid, cell)
        for lot in row["lots"]:
            if lot["mode"] == "public":
                continue
            count += 1
            key = (cell["id"] + "/" + lot["id"], "shop")
            if key not in positions:
                raise ValueError(f"No front entry mesh at {key[0]}")
        row_sources[cell["id"]] = row["glb_sha256"]
        entries.update(positions)
    crossings.append(end + CROSSING)
    receipts = dict(
        district=district["glb_sha256"], junctions=sha256_file(j), rows=row_sources
    )
    return ground, solid, entries, crossings, count, receipts


def clearance(ground, solid, crossings):
    # Join only subpixel cracks between paving stones. Preserve small bollards
    # and frames and conservatively budget one pixel for rasterisation.
    ground = cv2.morphologyEx(ground, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    allowed = np.zeros_like(ground)
    allowed[1 : round(3.24 * PPM)] = 255
    allowed[-round(3.24 * PPM) : -1] = 255
    for x in crossings:
        col, _ = coords(x, 0)
        allowed[1:-1, max(0, col - PPM) : col + PPM + 1] = 255
    free = ground & allowed & ~solid
    free[:, 0] = free[:, -1] = 0
    distances = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return distances / PPM


def graph(distances, entries, crossings):
    threshold = RADIUS + 1 / PPM
    edges = []
    nodes = {}
    errors = []

    def edge(a, b, kind):
        u, v = (nodes[k]["pixel"] for k in (a, b))
        x0, z0 = np.minimum(u, v)
        x1, z1 = np.maximum(u, v)
        if x0 != x1 and z0 != z1:
            raise ValueError("Expected an axis-aligned link")
        band = distances[z0 : z1 + 1, x0 : x1 + 1]
        radius = float(band.min())
        if radius < threshold:
            q, p = np.unravel_index(band.argmin(), band.shape)
            errors.append(
                dict(edge=[a, b], at=world(p + x0, q + z0), clearance=round(radius, 3))
            )
        edges.append(
            dict(
                endpoints=[a, b],
                kind=kind,
                length_m=round((x1 - x0 + z1 - z0) / PPM, 4),
                clearance_m=round(radius, 4),
            )
        )

    for side in ("N", "S"):
        lo = coords(crossings[0], 0)[0]
        hi = coords(crossings[-1], 0)[0]
        d = distances[:, lo : hi + 1].min(axis=1)
        if side == "S":
            d = d[::-1]
        # Find the safest straight line that can be used along the entire row.
        start, stop = round(1.37 * PPM), round(2.16 * PPM)
        raised = any(
            address.startswith(side) and isinstance(point, tuple)
            for (address, _), point in entries.items()
        )
        if raised:
            stop = round(2.94 * PPM)
        row = start + int(np.argmax(d[start:stop]))
        if side == "S":
            row = distances.shape[0] - 1 - row
        path = []
        for i, x in enumerate(crossings):
            name = f"{side}.cross.{i}"
            col = coords(x, 0)[0]
            nodes[name] = dict(pixel=(col, row), kind="crossing")
            path.append((col, name))
        for (addr, role), x in sorted(entries.items()):
            if not addr.startswith(side):
                continue
            x, step = x if isinstance(x, tuple) else (x, None)
            name = addr + "." + role
            col = coords(x, 0)[0]
            path.append((col, name + ".turn"))
            setback = 0.37 if role == "home" else 0.668
            if step is not None:
                setback = step + 0.408
            end = setback if side == "N" else WIDTH - setback
            nodes[name + ".turn"] = dict(pixel=(col, row), kind="turn")
            nodes[name] = dict(pixel=(col, coords(x, end)[1]), kind=role, address=addr)
            if step is not None:
                nodes[name]["limit"] = "bottom step"
            edge(name + ".turn", name, "approach")
            if role == "home":
                # The guided stair path starts on this strip, away from kerb furniture.
                z = 1.72 if side == "N" else WIDTH - 1.72
                a, b = sorted((coords(x, z)[1], coords(x, end)[1]))
                if distances[a : b + 1, col].min() < threshold:
                    errors.append(
                        dict(
                            approach=name,
                            reason="Stair camera starts behind an obstacle",
                        )
                    )
        path.sort()
        for (_, a), (_, b) in zip(path, path[1:]):
            edge(a, b, "pavement")
    for i in range(len(crossings)):
        edge(f"N.cross.{i}", f"S.cross.{i}", "crossing")
    for node in nodes.values():
        node["xz_m"] = world(*node["pixel"])
        del node["pixel"]
    return nodes, edges, errors


def diagram(path, ground, solid, distances, nodes, edges):
    image = np.full((*solid.shape, 3), (230, 236, 237), np.uint8)
    image[ground > 0] = (206, 215, 217)
    image[distances >= RADIUS + 1 / PPM] = (197, 210, 157)
    image[solid > 0] = (55, 64, 43)

    def pixel(label):
        return coords(*nodes[label]["xz_m"])

    for edge in edges:
        a, b = edge["endpoints"]
        cv2.line(
            image,
            pixel(a),
            pixel(b),
            (107, 102, 18)
            if edge["clearance_m"] >= RADIUS + 1 / PPM
            else (40, 32, 231),
            3,
            cv2.LINE_AA,
        )
    for k, node in nodes.items():
        if node["kind"] not in ("shop", "home"):
            continue
        x, y = pixel(k)
        cv2.circle(
            image,
            (x, y),
            8,
            (55, 115, 223) if node["kind"] == "home" else (87, 82, 24),
            -1,
            cv2.LINE_AA,
        )
        if node["kind"] == "shop":
            cv2.putText(
                image,
                node["address"],
                (x - 42, round(4.5 * PPM if y < 100 else (WIDTH - 4.1) * PPM)),
                cv2.FONT_HERSHEY_DUPLEX,
                0.56,
                (52, 65, 41),
                1,
                cv2.LINE_AA,
            )
    cv2.imwrite(str(path), image)


def audit(directory, out, preview=True):
    start = perf_counter()
    ground, solid, entries, crossings, count, receipts = load_scene(directory)
    distances = clearance(ground, solid, crossings)
    nodes, edges, errors = graph(distances, entries, crossings)
    result = dict(
        passed=not errors,
        seconds=round(perf_counter() - start, 3),
        lots=count,
        units="GLB world XZ in metres. Sample support height in the engine.",
        ppm=PPM,
        height_m=HEIGHT,
        radius_m=RADIUS,
        curb_step_m=0.125,
        defects=errors,
        nodes=nodes,
        edges=edges,
        inputs=receipts,
    )
    atomic_write_json(out, result)
    if preview:
        diagram(out.with_suffix(".png"), ground, solid, distances, nodes, edges)
    print(
        "Pavement",
        count,
        "lots",
        len(entries),
        "front doors",
        len(edges),
        "links",
        len(errors),
        "failures",
        result["seconds"],
        flush=True,
    )
    return result


def route(network, origin, destination):
    """Return a shortest horizontal polyline through checked approaches."""
    from heapq import heappop, heappush
    from collections import defaultdict

    if not network["passed"] or any(
        k not in network["nodes"] for k in (origin, destination)
    ):
        raise ValueError("Use checked graph nodes such as N01/M03.home")
    adjacency = defaultdict(list)
    for edge in network["edges"]:
        a, b = edge["endpoints"]
        adjacency[a].append((b, edge["length_m"]))
        adjacency[b].append((a, edge["length_m"]))
    queue = [(0.0, origin, None)]
    parents = {}
    while queue:
        cost, key, parent = heappop(queue)
        if key in parents:
            continue
        parents[key] = parent
        if key == destination:
            path = []
            while key is not None:
                path.append(key)
                key = parents[key]
            path.reverse()
            return dict(
                metres=round(cost, 3),
                nodes=path,
                xz_m=[network["nodes"][k]["xz_m"] for k in path],
            )
        for node, dist in adjacency[key]:
            if node not in parents:
                heappush(queue, (cost + dist, node, key))
    raise ValueError("Disconnected walking graph")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--route", nargs=2, metavar=("FROM", "TO"))
    args = p.parse_args()
    result = audit(args.directory, args.out)
    if args.route:
        print(json.dumps(route(result, *args.route)))
    if not result["passed"]:
        print(result["defects"][:4])
        raise SystemExit(1)
