"""Optional, cached court-facing windows. Keep the original street shells intact."""

from pathlib import Path
import os
import tempfile
from time import perf_counter
import numpy as np
from ...receipts import atomic_write_json, atomic_write_bytes, sha256_file
from ...verify.glb_audit import parse_glb_chunks
from ..runtime import restore_tangents
from ..surfaces import generate
from .addresses import read
from .cell import batch, triangles, read_lots
from .compile import code_digest, fingerprint
from .geometry import Lot, install_palette, rectangle
from .facade import sash
from .package import merge, encode
from .plan import Plan
from .proxy import Atlas, projection
from .credits import attach


def panels(plans):
    """Match the rear openings of the furnished kit and add shallow window wells."""
    joint = Lot(plans[0])
    for p in plans:
        s = Lot(p)
        s.origin = (p.offset, 0)
        w, d, b, e = p.w, p.depth, p.elbow, p.extra
        for i, (base, top) in enumerate(
            zip([0] + p.levels[1:], p.levels[1:] + [p.height])
        ):
            s.level = "Rear" + str(i)
            for start, end, count in [
                ((w - 0.002, d), (b, d), 1),
                ((b, d + e), (0.002, d + e), 2),
            ]:
                with s.along(start, end) as length:
                    s.select("Court")
                    z = p.levels[i] + 0.87
                    h = min(1.62, top - z - 0.45)
                    xs = [length * (j + 0.5) / count for j in range(count)]
                    holes = [rectangle(x - 0.535, x + 0.535, z, z + h) for x in xs]
                    s.prism("Brick", rectangle(0, length, base, top), 0, 0.22, holes)
                    for j, x in enumerate(xs):
                        sash(s, x, z, 1.07, h, j, exterior=False, blind=True)
                    if count == 2:
                        s.select("Rain")
                        x = 0.138
                        s.rod("Iron", (x, -0.09, base), (x, -0.09, top), 0.051, 8)
                        for dz in (0.38, 2.1):
                            s.box("Iron", x, -0.075, base + dz, 0.16, 0.18, 0.044)
                    if i == 0 and count == 1:
                        s.select("PlantBox", 0.008)
                        x = length / 2
                        s.box("Terracotta", x, -0.227, z - 0.27, 1.14, 0.28, 0.234)
                        s.box("Russet", x, -0.237, z - 0.168, 1.18, 0.329, 0.065)
                        for k in range(5):
                            s.oval(
                                "Plants",
                                x + (k - 2) * 0.211,
                                -0.239,
                                z - 0.108,
                                0.146,
                                0.143,
                                0.135,
                                6,
                            )
                            if k % 2 == 0:
                                s.oval(
                                    "Ochre",
                                    x + (k - 2) * 0.211,
                                    -0.271,
                                    z - 0.016,
                                    0.077,
                                    0.081,
                                    0.075,
                                    6,
                                )
        joint.parts.update(s.parts)
        joint.windows.extend(s.windows)
    return joint


def make(plans, out, maps, credit=None):
    import bpy
    from ..master import populate, save

    install_palette()
    s = panels(plans)
    populate(s, maps)
    bs = bpy.data.materials["Glazing"].node_tree.nodes["Principled BSDF"]
    bs.inputs["Alpha"].default_value = 0.215
    if credit:
        bpy.context.scene["source_credit"] = credit
    save(out, 1.0)
    glb = out / "building.glb"
    restore_tangents(glb)
    if credit:
        attach(glb, credit)
    return s.windows


def distant(plans, width, glb, source, out):
    """Sample the new geometry from the rear for the distant LOD."""
    doc, blob = parse_glb_chunks(glb)
    geo = list(triangles(doc, blob))
    for _, _, attrs, _ in geo:
        attrs["POSITION"][:, 2] *= -1
    height = max(p.height for p in plans) + 0.65
    pixels = projection(geo, doc, blob, width, height, 32)
    a = Atlas(pixels, None)
    for p in plans:
        x = p.offset
        d = p.depth
        h = p.height
        for u, v, y in [(x, x + p.elbow, d + p.extra), (x + p.elbow, x + p.w, d)]:
            # A small offset is sufficient for the distant tier. The detailed tier
            # replaces the complete wall, including the original blank triangles.
            y += 0.046
            uv = [
                ((xx / width), (1 - z / height))
                for xx, z in [
                    (v - 0.018, 0),
                    (u + 0.018, 0),
                    (u + 0.018, h),
                    (v - 0.018, h),
                ]
            ]
            a.face(
                [(v, y, 0), (u, y, 0), (u, y, h), (v, y, h)], uv=np.array(uv) * a.front
            )
        a.walls(x, x + p.elbow, d, d + p.extra, h + 0.332, h + 0.419, (157, 148, 132))
        a.walls(
            x + 0.105,
            x + p.elbow - 0.105,
            d + 0.04,
            d + p.extra - 0.082,
            h + 0.416,
            h + 0.428,
            (81, 83, 85),
        )
    with tempfile.TemporaryDirectory(dir=out) as stage:
        a.save(Path(stage))
        info = merge([(source, 0), (Path(stage) / "far.glb", 0)], out / "far.glb")
    atomic_write_json(out / "far.json", dict(**info, source=sha256_file(source)))


def windows(path, expected):
    """Probe the exported replacement from outside, including the back of each pane."""
    from mathutils.bvhtree import BVHTree
    from .apertures import probes

    doc, blob = parse_glb_chunks(path)
    verts, faces, owners = [], [], []
    for _, m, attrs, ix in triangles(doc, blob):
        p = attrs["POSITION"]
        ix = ix[p[ix, 2].min(axis=1) < -11]
        if not len(ix):
            continue
        ids, order = np.unique(ix.reshape(-1), return_inverse=True)
        faces.extend((order.reshape(-1, 3) + len(verts)).tolist())
        verts.extend(p[ids].tolist())
        owners.extend([doc["materials"][m]["name"]] * len(ix))
    bvh = BVHTree.FromPolygons(verts, faces, all_triangles=True)
    total = 0
    for pane in expected:
        x, y, z = pane["center"]
        w, h = pane["width"], pane["height"]
        for kind, u, v in probes((x, z - h / 2, w, h), False):
            back = kind == "void"
            start = -y + (0.021 if back else -0.5)
            limit = 0.05 if back else 0.64
            loc, n, idx, distance = bvh.ray_cast((u, v, start), (0, 0, 1), limit)
            mat = owners[idx] if loc is not None else ""
            proper = dict(
                glass={"Glazing"},
                void={""},
                frame={"Ivory"},
                jamb={"Brick", "Limestone"},
            )[kind]
            if mat not in proper or (kind == "glass" and abs(loc[2] + y) > 0.0005):
                raise ValueError(f"{pane['node']} {kind} hit {mat!r} near {u, v, y}")
            total += 1
    return total


def bundle(folder, cache):
    start = perf_counter()
    meta = read(folder / "street.json")
    spec = [meta["glb_sha256"], sha256_file(folder / "far.glb"), code_digest("shell")]
    for file in ("courts.py", "package.py", "cell.py", "proxy.py"):
        spec.append(sha256_file(Path(__file__).with_name(file)))
    signature = fingerprint(spec)
    out = cache / signature[:16]
    names = [
        "master.blend",
        "building.glb",
        "block.glb",
        "far.glb",
        "block.json",
        "far.json",
    ]
    if (out / "proof.json").exists():
        record = read(out / "proof.json")
        if record["key"] != signature or any(
            sha256_file(out / f) != record["files"][f] for f in names
        ):
            raise ValueError(f"Stale or edited court geometry {out}")
        return out
    out.mkdir(exist_ok=True, parents=True)
    maps = cache / ("tiles-" + code_digest("shell")[:16])
    if not (maps / "maps.json").exists():
        generate(maps)
        atomic_write_json(
            maps / "maps.json", {f.name: sha256_file(f) for f in maps.glob("*.png")}
        )
    if any(
        sha256_file(maps / f) != digest
        for f, digest in read(maps / "maps.json").items()
    ):
        raise ValueError("Check court materials")
    row, doc, blob = read_lots(folder)
    plans = []
    for lot in row["lots"]:
        if lot["mode"] == "public":
            continue
        data = read(folder / lot["path"] / "building.json")
        if data["glb_sha256"] != lot["glb_sha256"]:
            raise ValueError("Stale lot")
        plans.append(Plan(data["design"], lot["offset"], "shell"))
    remove = {p.id + f".F{i}.Back" for p in plans for i in range(len(p.levels))}
    if not remove.issubset({n["name"] for n in doc["nodes"]}):
        raise ValueError("Missing original back panels")
    keep = [n for n in doc["nodes"] if n["name"] not in remove]
    doc["nodes"] = keep
    doc["scenes"][0]["nodes"] = list(range(len(keep)))
    inserted = make(plans, out, maps, doc["asset"].get("copyright"))
    with tempfile.TemporaryDirectory(dir=out) as stage:
        root = Path(stage)
        atomic_write_bytes(root / "without.glb", encode(doc, blob))
        # Unused accessors remain in the temporary scene. The batch writer only
        # consumes triangles of live nodes, so old panel data cannot reach the output.
        merge(
            [(root / "without.glb", 0), (out / "building.glb", 0)], root / "street.glb"
        )
        tmp, buf = parse_glb_chunks(root / "street.glb")
        count = sum(len(ix) for *_, ix in triangles(tmp, buf))
        atomic_write_json(
            root / "street.json",
            {**row, "triangles": count, "glb_sha256": sha256_file(root / "street.glb")},
        )
        b = batch(root)
        (root / "block.glb").replace(out / "block.glb")
    attached = {
        **b,
        "court_source": row["glb_sha256"],
        "lots": [
            {**lot, "path": os.path.relpath(folder / lot["path"], out)}
            for lot in b["lots"]
        ],
    }
    atomic_write_json(out / "block.json", attached)
    distant(plans, row["length"], out / "building.glb", folder / "far.glb", out)
    probes = windows(out / "block.glb", inserted)
    atomic_write_json(
        out / "proof.json",
        dict(
            key=signature,
            source=row["glb_sha256"],
            windows=inserted,
            probes=probes,
            removed=sorted(remove),
            retained_nodes=len(keep),
            files={f: sha256_file(out / f) for f in names},
            seconds=perf_counter() - start,
        ),
    )
    print(
        "COURT",
        folder,
        len(inserted),
        probes,
        round(perf_counter() - start, 3),
        flush=True,
    )
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    options = parser.parse_args()
    for folder in options.folders:
        print(bundle(folder.resolve(), options.cache.resolve()), flush=True)
