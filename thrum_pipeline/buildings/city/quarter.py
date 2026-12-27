"""Lay out four-sided blocks from checked 42 m streets, preserving mesh instances."""

import argparse
from collections import Counter
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter
from .addresses import read
from .crossing import RUN, RETURN, SIDE, PITCH, WIDTH, kit
from .district import check_grid
from .package import merge, encode, stats
from ...receipts import atomic_write_bytes, atomic_write_json, sha256_file
from ...verify.glb_audit import parse_glb_chunks


def turn(x, z, r):
    """Cardinal rotations around glTF Y. Positive Z faces the street."""
    return ((x, z), (z, -x), (-x, -z), (-z, x))[r % 4]


def place(record, x, z):
    a, b = turn(x, z, record["r"])
    return [round(a + record["x"], 4), round(b + record["z"], 4)]


def entrances(folder, cell, listing, street):
    doors = []
    for lot in street["lots"]:
        if lot["mode"] == "public":
            continue
        if lot["mode"] != "shell":
            raise ValueError("Quarter expects separate exterior batches")
        lot_id = cell["id"] + "/" + lot["id"]
        local = listing["lots"][lot_id]
        if local["shell"]["baseline"]["sha256"] != lot["glb_sha256"]:
            raise ValueError(f"{folder} has a stale address index")
        direction = -1 if cell["opposite"] else 1

        def local_xz(x, z):
            return [
                round(direction * (x - cell["x"]), 4),
                round(direction * (z + cell["y"]), 4),
            ]

        outline = [local_xz(*p) for p in local["footprint_xz_m"]]
        approaches = {k: local_xz(*p) for k, p in local["approach_xz_m"].items()}
        if "shop" not in approaches:
            raise ValueError("Build this district with --check before placing it")
        if any(not (0 <= x <= RUN and -RETURN + 1.25 <= z <= 0) for x, z in outline):
            raise ValueError(f"Check clearance behind {lot_id} before turning a corner")
        doors.append(
            dict(
                lot=lot["id"],
                label=local["label"],
                offset=lot["offset"],
                outline=outline,
                approaches=approaches,
                asset=lot["glb_sha256"],
                storeys=len(local["levels_m"]),
                support=local["support"],
            )
        )
    return doors


def library(directories):
    sources = {}
    files = {}
    for i, folder in enumerate(directories):
        plan = read(folder / "layout.json")
        check_grid(plan)
        listing = read(folder / "addresses.json")
        district = read(folder / "district.json")
        checks = read(folder / "pavement.json")
        if (
            not checks["passed"]
            or checks["inputs"]["district"] != district["glb_sha256"]
        ):
            raise ValueError(f"Recheck and republish {folder}")
        for cell, record in zip(plan["cells"], district["cells"], strict=True):
            if any(cell[k] != record[k] for k in cell):
                raise ValueError("District transforms differ from recipes")
            name = cell["id"]
            here = folder / name
            base = (folder / record["path"]).resolve().parent
            row = read(base / "street.json")
            if row["length"] != RUN or row["family"] != "terrace":
                raise ValueError("Use 42 m terrace rows for the four-sided kit")
            if (
                any(
                    sha256_file(here / p) != row[q]
                    for p, q in [
                        ("layout.json", "survey"),
                        ("style.json", "art_direction"),
                    ]
                )
                or checks["inputs"]["rows"][name] != row["glb_sha256"]
            ):
                raise ValueError("Stale row, rerun district with checks")
            if not read(here / "style.json")["lots"][0].get("left_corner"):
                raise ValueError(f"{name} needs a fitted left return. Use --market")
            key = f"B{i + 1}.{name}"
            layers = {}
            for level in ("street", "far", "block"):
                f = base / (level + ".glb")
                receipt = read(f.with_suffix(".json"))
                if sha256_file(f) != receipt["glb_sha256"] or (
                    level != "street" and receipt["source"] != row["glb_sha256"]
                ):
                    raise ValueError(f"Recompile missing or stale {f}")
                layers[level] = key + "." + level
                files[layers[level]] = f
            sources[key] = dict(
                **layers,
                lots=entrances(folder, cell, listing, row),
                source=name,
                bundle=i,
            )
    if not sources:
        raise ValueError("Supply at least one checked district")
    return sources, files


def layout(size, templates, seed=0):
    """Order rows outwards from a junction, using each template before repeating."""
    if type(size) is not int or not 1 <= size <= 20:
        raise ValueError("Choose one to twenty blocks across")
    if len(templates) < 4:
        raise ValueError("Use four or more different row templates")
    assets, rows = [], []
    mid = size // 2
    focus = (mid * PITCH - WIDTH / 2,) * 2 if size > 1 else (SIDE / 2, SIDE + WIDTH / 2)
    for j in range(size + 1):
        for i in range(size + 1):
            x, z = i * PITCH, j * PITCH
            label = f"Q{i + 1:02}.{j + 1:02}"

            def add(name, key, u, v, r=0):
                assets.append(
                    dict(id=label + "." + name, far=key, x=x + u, z=z + v, r=r)
                )

            add("junction", "cross", -WIDTH, -WIDTH)
            if i == size or j == size:
                continue
            add("court", "garden", 0, 0)
            for r, (u, v) in enumerate([(0, SIDE), (SIDE, SIDE), (SIDE, 0), (0, 0)]):
                outside = (j == size - 1, i == size - 1, j == 0, i == 0)[r]
                face = "SENW"[r]
                row = dict(id=label + face, x=x + u, z=z + v, r=r)
                rows.append(row)
                if r < 2 or outside:
                    add(face + "line", "stripe", u, v, r)
                if outside:
                    add(face + "rim", "edge", u, v, r)

    def proximity(row):
        return math.dist(place(row, RUN * 0.5, 0), focus)

    # Use the complete library once. On reuse, exclude the other three rows
    # on this block and favour spatial separation over sequential repetition.
    names = list(templates)
    locations = {k: [] for k in names}
    neighbours = {}
    for n, row in enumerate(sorted(rows, key=proximity)):
        position = place(row, RUN / 2, 0)
        used = neighbours.setdefault(row["id"][:-1], set())
        start = (seed + n) % len(names)
        candidates = [k for k in names[start:] + names[:start] if k not in used]

        def priority(name):
            known = locations[name]
            space = min((math.dist(position, p) for p in known), default=math.inf)
            # Avoid looking directly at the same shop on opposite sides.
            return (bool(known), space < PITCH * 0.72, len(known), -space)

        key = min(candidates, key=priority)
        used.add(key)
        locations[key].append(position)
        t = templates[key]
        row.update(
            template=key,
            far=t["far"],
            block=t["block"],
            distance=round(proximity(row), 4),
        )
        x, z = place(row, RUN, 0)
        assets.append(
            dict(
                id=row["id"] + ".return",
                far="kerb",
                block="corner",
                parents=[row["id"], row["id"][:-1] + "ENWS"[row["r"]]],
                r=row["r"],
                x=x,
                z=z,
            )
        )
    return dict(
        blocks=size * size,
        side=size,
        span_m=size * PITCH + WIDTH,
        pitch=PITCH,
        focus=focus,
        rows=rows,
        assets=assets,
    )


def index(plan, library):
    result = {}
    for row in plan["rows"]:
        for item in library[row["template"]]["lots"]:
            address = row["id"] + "/" + item["lot"]
            result[address] = dict(
                row=row["id"],
                label=item["label"],
                source=row["template"] + "/" + item["lot"],
                asset=item["asset"],
                storeys=item["storeys"],
                support=item["support"],
                origin_xz_m=place(row, item["offset"], 0),
                yaw_degrees=90 * row["r"],
                footprint_xz_m=[place(row, *v) for v in item["outline"]],
                approach_xz_m={
                    k: place(row, *v) for k, v in item["approaches"].items()
                },
                enterable=False,
            )
    return result


def selection(plan, near):
    detailed = {
        r["id"] for r in sorted(plan["rows"], key=lambda r: r["distance"])[:near]
    }
    for piece in plan["assets"] + plan["rows"]:
        detail = any(k in detailed for k in piece.get("parents", [piece["id"]]))
        yield piece, piece["block" if detail else "far"]


def assemble(directory, plan, files, near):
    """One buffer per unique component. Repeated nodes share actual GLB meshes."""
    selected = list(selection(plan, near))
    keys = list(dict.fromkeys(key for _, key in selected))
    # Merge performs the same map de-duplication as the standalone street output.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        base = Path(tmp) / "source.glb"
        merge([(files[k], 0) for k in keys], base)
        doc, data = parse_glb_chunks(base)
    pool = doc["nodes"]
    nodes = {}
    count = 0
    for key in keys:
        src = read(files[key].with_suffix(".json"))
        length = src["nodes"]
        nodes[key] = pool[count : count + length]
        count += length
    if count != len(pool):
        raise ValueError("Component node count differs from package")
    doc["nodes"] = []
    doc["scenes"][0]["name"] = "Market quarter"
    doc["asset"]["generator"] = "Thrum quarter"
    triangles = 0
    for item, key in selected:
        r = item["r"]
        for node in nodes[key]:
            if set(node) - {"mesh", "translation", "name", "extras"}:
                raise ValueError("Expected static mesh")
            x, y, z = node.get("translation", [0, 0, 0])
            x, z = place(item, x, z)
            instance = dict(
                node, name=item["id"] + "." + node["name"], translation=[x, y, z]
            )
            if r:
                instance["rotation"] = [
                    0.0,
                    math.sin(math.pi * r / 4),
                    0.0,
                    math.cos(math.pi * r / 4),
                ]
            doc["nodes"].append(instance)
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                triangles += doc["accessors"][prim["indices"]]["count"] // 3
    doc["scenes"][0]["nodes"] = list(range(len(doc["nodes"])))
    path = directory / ("square.glb" if near else "skyline.glb")
    digest = atomic_write_bytes(path, encode(doc, data))
    info = stats(doc)
    info.update(
        unique_triangles=info["triangles"],
        triangles=triangles,
        bytes=path.stat().st_size,
        glb_sha256=digest,
        components=len(keys),
        active_rows=near,
        side=plan["side"],
        focus=plan["focus"],
        span_m=plan["span_m"],
        pitch=PITCH,
    )
    atomic_write_json(path.with_suffix(".json"), info)
    print(path, info, flush=True)
    return info


def build(
    directory,
    inputs,
    size=None,
    near=None,
    seed=None,
    check=False,
    viewer=False,
    courts=False,
    cache=None,
    edit_from=None,
    patch=None,
):
    if edit_from or patch:
        if (
            not (edit_from and patch)
            or inputs
            or courts
            or cache
            or any(v is not None for v in (size, near, seed))
        ):
            raise ValueError(
                "Supply both --edit-from and --patch. New editions inherit all layout options."
            )
        from .quarter_edit import edition

        return edition(
            edit_from.resolve(),
            read(patch),
            directory.resolve(),
            check=check,
            viewer=viewer,
        )
    size = 3 if size is None else size
    seed = 0 if seed is None else seed
    near = 4 if near is None else near
    begin = perf_counter()
    directory = directory.resolve()
    cache = (cache or directory).resolve()
    directory.mkdir(exist_ok=True, parents=True)
    if not inputs:
        raise ValueError("Provide checked district folders for a new quarter")
    templates, files = library([p.resolve() for p in inputs])
    tiles = layout(size, templates, seed)
    if not 1 <= near <= len(tiles["rows"]):
        raise ValueError("Specify how many nearby sides to load")
    sources_s = perf_counter() - begin
    files.update(kit(directory / "kit"))
    kit_s = perf_counter() - begin - sources_s
    if courts:
        from .courts import bundle
        from .garden import add as plant_courts

        plant_courts(tiles, files, cache)
        tiles["courts"] = {}
        for key in sorted({r["template"] for r in tiles["rows"]}):
            entry = templates[key]
            row = files[entry["street"]].parent
            revised = bundle(row, cache / "courts")
            for mode in ("block", "far"):
                files[entry[mode]] = revised / (mode + ".glb")
            tiles["courts"][key] = os.path.relpath(revised / "proof.json", directory)
    courts_s = perf_counter() - begin - sources_s - kit_s
    return finish(
        directory,
        inputs,
        near,
        tiles,
        templates,
        files,
        begin,
        dict(sources_s=sources_s, kit_s=kit_s, courts_s=courts_s),
        check,
        viewer,
    )


def finish(
    directory,
    inputs,
    near,
    tiles,
    templates,
    files,
    begin,
    stages,
    check=False,
    viewer=False,
):
    from .quarter_edit import inventory

    active = {row["template"] for row in tiles["rows"]}
    templates = {k: v for k, v in templates.items() if k in active}
    names = {t[k] for t in templates.values() for k in ("street", "block", "far")}
    names.update(
        piece[k] for piece in tiles["assets"] for k in ("block", "far") if k in piece
    )
    files = {k: v for k, v in files.items() if k in names}
    if "courts" in tiles:
        tiles["courts"] = {k: v for k, v in tiles["courts"].items() if k in active}
    addresses = index(tiles, templates)
    targets = dict(
        version=1,
        axes="GLB world XZ metres, right handed, Y up. Rotate by 90*r degrees, then translate.",
        inputs=[os.path.relpath(f.resolve(), directory) for f in inputs],
        lots=addresses,
        rows={
            k: dict(
                source=t["source"],
                input=t["bundle"],
                **{
                    label: os.path.relpath(
                        files[t["street"]].with_name(name + ".json"), directory
                    )
                    for label, name in (
                        ("recipe", "layout"),
                        ("style", "style"),
                        ("manifest", "street"),
                    )
                },
            )
            for k, t in templates.items()
        },
    )
    atomic_write_json(directory / "addresses.json", targets)
    tiles["digests"] = {
        k: read(v.with_suffix(".json"))["glb_sha256"] for k, v in files.items()
    }
    atomic_write_json(directory / "templates.json", templates)
    tiles["paths"] = {k: os.path.relpath(v, directory) for k, v in files.items()}
    atomic_write_json(directory / "plan.json", tiles)
    atomic_write_json(directory / "inventory.json", inventory(directory))
    skyline = assemble(directory, tiles, files, 0)
    square = assemble(directory, tiles, files, near)
    timings = dict(
        **stages,
        build_s=perf_counter() - begin,
        addresses=len(addresses),
        unique=len({r["asset"] for r in addresses.values()}),
        labels=len({r["label"] for r in addresses.values()}),
        blocks=tiles["blocks"],
        rows=len(tiles["rows"]),
        counts=Counter(r["template"] for r in tiles["rows"]),
        skyline=skyline,
        square=square,
    )
    atomic_write_json(directory / "timings.json", timings)
    if check or viewer:
        from .quarter_paths import inspect

        inspect(directory, tiles, templates, files, addresses)
    if check:
        from .engines import run

        if tiles.get("courts"):
            from .locks import compare
            from .apertures import audit as check_windows

            for key in tiles["courts"]:
                t = templates[key]
                folder = directory / "checks" / key
                original = files[t["street"]]
                amended = files[t["block"]]
                if not compare(original, amended, folder)["bit_exact"]:
                    raise ValueError(
                        f"{key} changed at the street while adding rear windows"
                    )
                if not check_windows(amended, folder / "windows.json")["passed"]:
                    raise ValueError(f"{key} has a blocked street window")
        if not run(
            [directory / "skyline.glb", directory / "square.glb"],
            directory / "imports.json",
            godot=False,
        ):
            raise ValueError("Check quarter imports")
    if viewer:
        from .quarter_stream import publish

        publish(directory, tiles, files, addresses, near)
    timings.update(command_s=perf_counter() - begin)
    atomic_write_json(directory / "timings.json", timings)
    return timings


if __name__ == "__main__":
    from .cli import quarter_arguments

    opt = quarter_arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    build(**vars(opt))
