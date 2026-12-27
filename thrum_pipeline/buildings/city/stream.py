"""Publish independently replaceable glTF street cells with a shared, immutable map pool."""

from pathlib import Path
import argparse
import gzip
import json
import subprocess
from collections import Counter
from time import perf_counter
from ...receipts import atomic_write_json, atomic_write_bytes, sha256_bytes, sha256_file
from ...verify.glb_audit import parse_glb_chunks
from .package import stats


def encoded(record):
    return json.dumps(
        record, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


class Library:
    def __init__(self, out):
        self.out = out
        self.out.mkdir(exist_ok=True, parents=True)
        self.files = {}
        self.references = Counter()

    def store(self, data, ext):
        key = sha256_bytes(data) + "." + ext
        self.references[key] += 1
        if key not in self.files:
            path = self.out / key
            if path.exists():
                if sha256_file(path) != key[: -len(ext) - 1]:
                    raise ValueError(
                        f"Different content at {path}. Preserve edits and publish to a new directory."
                    )
            else:
                atomic_write_bytes(path, data)
            self.files[key] = dict(
                bytes=len(data),
                gzip=len(gzip.compress(data, compresslevel=3, mtime=0))
                if ext not in ("png", "jpg")
                else len(data),
            )
        return key

    def add(self, path, expected=None):
        source = sha256_file(path)
        if expected and source != expected:
            raise ValueError(f"Unexpected digest for {path}")
        doc, blob = parse_glb_chunks(path)
        if len(doc["buffers"]) != 1 or doc.get("extensionsRequired"):
            raise ValueError("This publisher accepts compiler-generated GLB files")
        views = doc["bufferViews"]

        def raw(index):
            view = views[index]
            a = view.get("byteOffset", 0)
            return bytes(blob[a : a + view["byteLength"]])

        images = set()
        dependencies = []
        for im in doc.get("images", []):
            ext = {"image/png": "png", "image/jpeg": "jpg"}.get(im["mimeType"])
            if not ext:
                raise ValueError("Only embedded PNG and JPEG materials are supported")
            k = im.pop("bufferView")
            im["uri"] = self.store(raw(k), ext)
            images.add(k)
            dependencies.append(im["uri"])
        binary = bytearray()
        geometry = []
        remap = {}
        for i, v in enumerate(views):
            if i in images:
                continue
            binary += bytes(-len(binary) % 4)
            remap[i] = len(geometry)
            geometry.append({**v, "byteOffset": len(binary)})
            binary += raw(i)
        for a in doc["accessors"]:
            if a.get("sparse") or a.get("bufferView") not in remap:
                raise ValueError("Unexpected accessor layout")
            a["bufferView"] = remap[a["bufferView"]]
        doc["bufferViews"] = geometry
        uri = self.store(bytes(binary), "bin")
        doc["buffers"] = [dict(byteLength=len(binary), uri=uri)]
        uri_doc = self.store(encoded(doc), "gltf")
        return dict(
            uri=uri_doc,
            source=source,
            files=list(dict.fromkeys([uri_doc, uri, *dependencies])),
            original_bytes=path.stat().st_size,
            **stats(doc),
        )


def stats_for(items, files):
    assets = {f for row in items for f in row["files"]}
    return dict(
        models=len(items),
        unique_files=len(assets),
        triangles=sum(r["triangles"] for r in items),
        primitives=sum(r["primitives"] for r in items),
        standalone_bytes=sum(r["original_bytes"] for r in items),
        shared_bytes=sum(files[f]["bytes"] for f in assets),
        gzip_bytes=sum(files[f]["gzip"] for f in assets),
    )


def publish(directory, out, viewer=False, enter=(), roads=None):
    start = perf_counter()
    plan = json.loads((directory / "layout.json").read_text())
    from .district import check_grid

    check_grid(plan)
    from .walkways import audit as check_routes
    from .addresses import index as address_index

    if roads is None:
        roads = check_routes(directory, directory / "pavement.json")
    if not roads["passed"]:
        raise ValueError("Check blocked street approaches in pavement.json")
    from .visits import address_map, prepare_row

    options = address_map(enter, plan)
    visits = []
    src = json.loads((directory / "district.json").read_text())
    if not len(src["cells"]) == len(plan["cells"]) == plan["blocks"] * 2:
        raise ValueError("Partial street layout")
    lib = Library(out)
    junctions = lib.add(directory / "junctions.glb")
    cells = []
    credits = []
    from .credits import fields, attribution

    for c, record in zip(plan["cells"], src["cells"]):
        if any(c[k] != record[k] for k in ("id", "x", "y", "opposite", "pair")):
            raise ValueError("Layout was edited. Rebuild the street before packing.")
        local = directory / c["id"]
        base = (directory / record["path"]).resolve().parent
        if base.name != c["id"]:
            raise ValueError("Incorrect cell path")
        row = json.loads((base / "street.json").read_text())
        if fields(row) and fields(row) not in credits:
            credits.append(fields(row))
        if row["survey"] != sha256_file(local / "layout.json") or row[
            "art_direction"
        ] != sha256_file(local / "style.json"):
            raise ValueError(
                f"Stale cell {c['id']}. Rebuild after editing the layout or shop style."
            )
        payload = {}
        if c["id"] in options:
            choices = prepare_row(
                base, options[c["id"]], directory / "visits" / c["id"]
            )
            payload["visits"] = []
            for info, house in choices:
                asset = lib.add(house)
                visits.append(asset)
                payload["visits"].append({**info, "asset": asset})
        for key in ["block", "far"]:
            manifest = json.loads((base / (key + ".json")).read_text())
            if manifest["source"] != row["glb_sha256"]:
                raise ValueError("Cell tiers have different source layouts")
            payload[key] = lib.add(base / (key + ".glb"), manifest["glb_sha256"])
        lots = []
        for lot in row["lots"]:
            if lot["mode"] == "public":
                continue
            data = json.loads((base / lot["path"] / "building.json").read_text())
            if data["glb_sha256"] != lot["glb_sha256"]:
                raise ValueError("Stale lot")
            design = data["design"]
            lots.append(
                dict(
                    address=c["id"] + "/" + lot["id"],
                    label=design["label"],
                    shop=design["trade"]
                    if row["family"] == "harbour"
                    else design["shop"],
                    local_x=lot["offset"],
                    width=design["width"],
                    storeys=len(data["levels"]),
                    lot_source=lot["glb_sha256"],
                )
            )
        x = c["x"] - row["length"] * c["opposite"]
        cells.append(dict(**c, range_m=[x, x + row["length"]], lots=lots, **payload))
    address_index(directory, roads, enter)
    files = lib.files
    low = [c["far"] for c in cells]
    near = [c["block"] for c in cells]
    metrics = dict(
        all_detail=stats_for([junctions, *near], files),
        skyline=stats_for([junctions, *low], files),
        package=stats_for([junctions, *low, *near, *visits], files),
        map_bytes_saved=sum(
            (n - 1) * files[f]["bytes"]
            for f, n in lib.references.items()
            if f.endswith((".png", ".jpg"))
        ),
    )
    groups = []
    for i in range(plan["blocks"]):
        group = [c["block" if c["pair"] == i else "far"] for c in cells]
        groups.append(stats_for([junctions, *group], files))
    result = dict(
        version=1,
        axes="Y up, metres. Translation (x, 0, -y). Opposite faces rotate by pi about Y before translation.",
        cells=cells,
        length=src["length"],
        focus=src["focus"],
        junctions=junctions,
        files=files,
        stats=metrics,
        paired=groups,
        geometry_source=src["glb_sha256"],
        paths={k: roads[k] for k in ("nodes", "edges", "height_m", "radius_m", "ppm")},
    )
    if credits:
        result["credits"] = credits
        (out / "CREDIT.txt").write_text(
            "".join(attribution(c) + "\n" for c in credits), encoding="utf-8"
        )
    atomic_write_json(out / "world.json", result)
    print("SHARED", metrics, "seconds", round(perf_counter() - start, 3), flush=True)
    if viewer:
        subprocess.run(
            ["node", Path(__file__).with_name("stream-build.mjs"), out.resolve()],
            check=True,
            cwd=Path(__file__).resolve().parents[3],
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--viewer", action="store_true")
    p.add_argument(
        "--enter",
        metavar="CELL/LOT",
        nargs="+",
        default=[],
        help="Optional CELL/LOT addresses to furnish for on-demand loading",
    )
    publish(**vars(p.parse_args()))
