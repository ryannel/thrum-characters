"""Publish a street-level world in which rows and corner parts load independently."""

import argparse
from pathlib import Path
import tempfile
import subprocess
from time import perf_counter
import cv2
import numpy as np
from .addresses import read
from .package import encode
from .stream import Library, stats_for
from .credits import fields, attribution
from ...receipts import atomic_write_json, atomic_write_bytes, sha256_file
from ...verify.glb_audit import parse_glb_chunks


def preview(path, tmp):
    """Bound texture memory of always-resident facade atlases in the web review.

    Preserve full-resolution GLBs on disk, including all the front stores and their
    normal maps. The far tier uses the same geometry and unlit projection.
    """
    doc, blob = parse_glb_chunks(path)
    views = doc["bufferViews"]
    data = bytearray()
    photos = {
        i["bufferView"] for i in doc.get("images", []) if i["mimeType"] == "image/jpeg"
    }
    for idx, view in enumerate(views):
        offset = view.get("byteOffset", 0)
        raw = blob[offset : offset + view["byteLength"]]
        if idx in photos:
            rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if rgb.shape[1] > 1900:
                w = 1560
                h = round(rgb.shape[0] * w / rgb.shape[1])
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
                ok, img = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise ValueError("Check JPEG encoder")
                raw = img.tobytes()
        data += b"\0" * (-len(data) % 4)
        view.update(byteOffset=len(data), byteLength=len(raw))
        data.extend(raw)
    atomic_write_bytes(tmp, encode(doc, data))


def publish(directory, plan, files, addresses, near=4, viewer=True):
    start = perf_counter()
    out = directory / "shared"
    library = Library(out)
    roads = read(directory / "pavement.json")
    if not roads["passed"] or roads["plan"] != sha256_file(directory / "plan.json"):
        raise ValueError("Check the quarter before publication")
    keys = {r["far"] for r in plan["rows"] + plan["assets"]}
    hi = {r["block"] for r in plan["rows"] + plan["assets"] if "block" in r}
    assets = {}
    credits = []
    with tempfile.TemporaryDirectory(dir=out) as stage:
        for key in sorted(keys | hi):
            path = files[key].resolve()
            receipt = read(path.with_suffix(".json"))
            if (
                receipt["glb_sha256"] != sha256_file(path)
                or plan.get("digests", {}).get(key, receipt["glb_sha256"])
                != receipt["glb_sha256"]
            ):
                raise ValueError(f"{path} changed")
            if key.endswith(".far"):
                tmp = Path(stage) / "preview.glb"
                preview(path, tmp)
                item = library.add(tmp)
                item["original"] = receipt["glb_sha256"]
            else:
                item = library.add(path, receipt["glb_sha256"])
            if item["triangles"] != receipt["triangles"]:
                raise ValueError("Check publication")
            assets[key] = item
    lots = {}
    for address, lot in addresses.items():
        support = fields(lot["support"])
        if support and support not in credits:
            credits.append(support)
        lots[address] = {
            k: lot[k]
            for k in ("label", "row", "footprint_xz_m", "approach_xz_m", "storeys")
        }
    if credits:
        (out / "CREDIT.txt").write_text(
            "".join(attribution(c) + "\n" for c in credits), encoding="utf-8"
        )
    metrics = dict(
        skyline=stats_for([assets[k] for k in sorted(keys)], library.files),
        package=stats_for(list(assets.values()), library.files),
    )
    world = {k: v for k, v in plan.items() if k not in ("paths", "courts", "digests")}
    world.update(
        kind="quarter",
        metrics=metrics,
        library=assets,
        credits=credits,
        lots=lots,
        files=library.files,
        near=near,
        courts=bool(plan.get("courts")),
        roads={k: roads[k] for k in ("nodes", "edges")},
    )
    atomic_write_json(out / "world.json", world)
    elapsed = perf_counter() - start
    print("SHARED", len(assets), metrics, round(elapsed, 3), flush=True)
    if viewer:
        subprocess.run(
            ["node", Path(__file__).with_name("stream-build.mjs"), out.resolve()],
            check=True,
        )
    atomic_write_json(
        out / "publish.json",
        dict(**metrics, seconds=elapsed, with_viewer_s=perf_counter() - start),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--no-viewer", action="store_true")
    args = p.parse_args()
    base = args.directory.resolve()
    plan = read(base / "plan.json")
    paths = {k: base / v for k, v in plan["paths"].items()}
    publish(
        base,
        plan,
        paths,
        read(base / "addresses.json")["lots"],
        read(base / "square.json")["active_rows"],
        not args.no_viewer,
    )
