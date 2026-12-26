"""Trace selected Ciara rows from archived Git blobs, without network or inference."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

ARCHIVE = Path(__file__).resolve().parents[2] / ".cache/krea83/history"
FILES = ARCHIVE / "dataset-check"
STOCK = "krea2_turbo_fp8_scaled.safetensors"
ALTERNATE = "fineporn_v4_int8.safetensors"
VERSIONS = ("2c2dabfd", "0718b54d", "ad8c9397")
PINS = {
    "index.json": "6c3ad445deb66e08bf35cc80ca44e1b5c3cbccc8ca4247f8b70f0815b2796fa9",
    "extra.json": "fb4aa23e6a00ae8494c35b92e4fb75ecb67635dd0cfc1289df62d2ee7a4dbd95",
}


def inventory():
    for name, pin in PINS.items():
        if hashlib.sha256((FILES / name).read_bytes()).hexdigest() != pin:
            raise ValueError(name)
    rows = [
        dict(oid=s, **v)
        for s, v in json.loads((FILES / "index.json").read_bytes()).items()
    ]
    rows += json.loads((FILES / "extra.json").read_bytes())
    for r in rows:
        k = r["oid"]
        data = (FILES / k).read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != k:
            raise ValueError(k)
    return rows


def select(rows, stem, rev=None):
    hits = {
        q["oid"]
        for q in rows
        if q["path"].endswith("/" + stem) and (not rev or q["commit"].startswith(rev))
    }
    if len(hits) != 1:
        raise ValueError((stem, hits))
    return hits.pop()


def item(rows, stem, rev=None):
    return json.loads((FILES / select(rows, stem, rev)).read_bytes())


def resolve(doc, default):
    """Match the pinned loader's override priority and per-framing seed."""
    for variant in doc["variants"]:
        for f in doc["framings"]:
            for seed in variant.get("seeds", doc["seeds"]):
                yield dict(
                    id=f["id"],
                    variant=variant["id"],
                    seed=f.get("seed", seed),
                    steps=variant.get("steps", doc.get("steps", 8)),
                    model=variant.get("unet", doc.get("unet", default)),
                    strength=float(variant.get("strength", 0)),
                    custom=bool(variant.get("extra_loras", doc.get("extra_loras"))),
                    width=f["w"],
                    height=f["h"],
                )


def audit():
    rows = inventory()
    script = (FILES / select(rows, "bodysweep.py")).read_text()
    default = re.search(r'^FINEPORN = "(.*)"', script, re.M)[1]
    if (
        default != ALTERNATE
        or 'v.get("unet", plan.get("unet", FINEPORN))' not in script
        or 'wf["4"]["inputs"]["unet_name"] = c["unet"]' not in script
    ):
        raise ValueError("Check loader")
    workflow = item(rows, "amy-krea2-turbo.api.json")
    if (
        workflow["4"]["inputs"]["unet_name"] != STOCK
        or workflow["11"]["inputs"]["steps"] != 8
    ):
        raise ValueError("Check template")

    def group(filename, version=None):
        oid = select(rows, filename, version)
        doc = json.loads((FILES / oid).read_bytes())
        return [dict(recipe=filename, oid=oid, **v) for v in resolve(doc, default)]

    def parts(name):
        return [r for f in item(rows, name + ".json")["parts"] for r in group(f)]

    def unique(cells):
        data = {r["id"]: r for r in cells}
        if len(data) != len(cells):
            raise ValueError("Repeated records")
        return data

    v1 = unique(parts("dataset-v2-plan") + parts("clothed-02"))
    for i in [1, 2, 3]:
        (row,) = group(f"dataset-v2-fix.{i}.json")
        if row["id"] not in v1:
            raise ValueError(row)
        v1[row["id"]] = row
    v1.pop("C24_cardigan_only")
    (bar,) = [r for r in group("clothed-02-bar.json") if r["seed"] == 707]
    v1[bar["id"]] = bar
    v2 = unique(parts("dataset-v3") + parts("left-01"))
    for r in group("band-fix.1.json"):
        if r["id"] not in v2:
            raise ValueError(r)
        v2[r["id"]] = r
    v3 = unique(parts("dataset-v4"))
    output = []

    def record(label, records):
        output.extend([dict(group=label, **row) for row in records])

    record("initial", group("dataset-v1-plan.json", "ffcc8475"))
    record(
        "hero",
        [r for r in group("dataset-v1-plan.json", "2c2dabfd") if r["id"] == "F_hero"],
    )
    for idx, (data, rev) in enumerate(zip((v1, v2, v3), VERSIONS), 1):
        tree = json.loads((ARCHIVE / f"tree-{rev}.json").read_bytes())
        names = {
            r["path"].rsplit("/", 1)[1][6:-4]
            for r in tree["tree"]
            if r["path"].startswith(f"characters/ciara/dataset/v{idx}/ciara_")
            and r["path"].endswith(".txt")
        }
        if (
            tree["truncated"]
            or not tree["sha"].startswith(rev)
            or tree["sha"] not in {q["commit"] for q in rows}
            or names != set(data)
            or len(names) != (54, 62, 62)[idx - 1]
        ):
            raise ValueError((rev, names ^ set(data)))
        record("train" + str(idx), data.values())
    if any(r["strength"] or r["custom"] for r in output):
        raise ValueError("Other conditioning found")
    record("faceSearch", group("hs-front-07.json"))
    for idx in (1, 2, 3):
        record("eval" + str(idx), group(f"krea2-v{idx}/eval-A.json"))
    headers = list(output[0])
    path = ARCHIVE / "dataset-checkpoints.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    counts = {}
    for name in dict.fromkeys(r["group"] for r in output):
        docs = [q for q in output if q["group"] == name]
        counts[name] = dict(
            count=len(docs),
            turbo=sum(q["model"] == STOCK for q in docs),
            alternate=sum(q["model"] == ALTERNATE for q in docs),
            characterWeight=sum(bool(q["strength"]) for q in docs),
            steps=dict(Counter(str(q["steps"]) for q in docs)),
        )
    for idx in [4, 5, 6]:
        manifest = item(rows, f"v{idx}/manifest.json", "d82a5db8")
        readme = (FILES / select(rows, f"v{idx}/README.md", "d82a5db8")).read_text()
        if "fineporn_v4_int8" not in readme:
            raise ValueError("Missing version declaration")
        counts[f"train{idx}"] = dict(
            count=len(manifest),
            declared=ALTERNATE,
            heads={
                m["cell"]: [m["hair"], m["colour"], m["seed"]]
                for m in manifest
                if m["cell"] in ("A1_H_front", "A8_H_front_soft")
            },
        )
    data = dict(
        plans=counts,
        default=default,
        template=STOCK,
        loader=select(rows, "bodysweep.py"),
        csv=hashlib.sha256(path.read_bytes()).hexdigest(),
        index=PINS,
        limitation="Recipe decisions only. Run-time cells.json files were not checked in.",
    )
    (ARCHIVE / "training.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n"
    )
    for k, v in counts.items():
        print(k, v)
    return data


if __name__ == "__main__":
    audit()
