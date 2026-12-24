"""An immutable local turnaround from the selected study 83 trial, no remote work."""

import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from subject98 import SUBJECT

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANK = HERE.parent / "83-body"
HOME = SUBJECT.home
RAW = SUBJECT.raw
sys.path.insert(0, str(BANK))
sys.path.insert(0, str(ROOT / "pipeline"))

from h3_body import read, digest  # noqa: E402
from h3_cameras import read_photo  # noqa: E402
from h3_colour import broad, exclude, pigment  # noqa: E402
from h3_local_relief import bind, local_normals  # noqa: E402
from h3_sequence import inputs  # noqa: E402

AXES = ("front", "left", "rear", "right")
FIT = (*AXES, "left45", "right45")
CHECK = ("left135", "right135", "high", "low")
ORBIT = (
    "front",
    "left45",
    "left",
    "left135",
    "rear",
    "right135",
    "right",
    "right45",
    "high",
    "low",
)
ORDER = (
    "front",
    "left45",
    "left",
    "left135",
    "rear",
    "high",
    "right45",
    "right",
    "right135",
    "low",
)
SPEC = "orla-orbit.json"


def identity():
    if HOME != ROOT / ".cache/sculpt98/E":
        raise ValueError("This loader only prepares the original E study")
    cast = read(BANK / SPEC)
    pins = read(BANK / "h3-turns.json")["files"]
    sensors = read(BANK / "h3-sensors.json")
    rows = inputs(cast, pins, ORBIT)
    assert set(ORBIT) == set(cast["selection"]) and [r["view"] for r in rows] == list(
        ORBIT
    )
    jobs = {}
    for name in ORBIT:
        job = cast["selection"][name]
        jobs[name] = dict(
            job=job,
            source={
                p: pins[job][p]
                for p in ("image.png", "receipt.json", "fields.json", "fields.npz")
            },
            regions=sensors[job],
        )
    if len({k["source"]["image.png"] for k in jobs.values()}) != len(ORBIT):
        raise ValueError("Duplicated source")
    return dict(
        character=cast["id"],
        height_m=cast["heightMetres"],
        spec=digest(BANK / SPEC),
        frames=jobs,
    ), pins


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    s = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(s)
    tmp.replace(path)


def verify(row):
    d = RAW / row["job"]
    for file, h in (row["source"] | row["regions"]).items():
        if digest(d / file) != h:
            raise ValueError(f"Unmatched {row['job']}/{file}")


def read_fields(name, keys=None):
    info = read(HOME / "lock.json")
    p = HOME / "fields" / (name + ".npz")
    if digest(p) != info["cached"][name]:
        raise ValueError(f"Unverified {name} field cache")
    with np.load(p, allow_pickle=False) as data:
        return {k: data[k] for k in (keys or data.files)}


def build():
    start = time.monotonic()
    spec, pins = identity()
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    d = HOME / "fields"
    d.mkdir(exist_ok=True, parents=True)
    lock = HOME / "lock.json"
    old = read(lock) if lock.exists() else {}
    if old and old.get("fingerprint") != key:
        raise ValueError("Target changed. Use a new study directory.")
    hashes = {}
    for name, row in spec["frames"].items():
        out = d / (name + ".npz")
        verify(row)
        if (
            out.exists()
            and name in old.get("cached", {})
            and digest(out) == old["cached"][name]
        ):
            hashes[name] = old["cached"][name]
            continue
        p = bind(read_photo(row["job"], pins, spec["height_m"]))
        v = p.view
        z, n = broad(p.rgb, v)
        detail, _ = local_normals(p, n)
        fine = np.where(exclude(p.rgb)[:, :, None], n, detail)
        tmp = out.with_suffix(".tmp")
        with tmp.open("wb") as fd:
            np.savez_compressed(
                fd,
                normal=fine.astype("float32"),
                depth=z.astype("float32"),
                valid=v.valid,
                mask=v.foreground,
                coverage=pigment(p.rgb),
                exclude=exclude(p.rgb),
                pose=p.joints,
                angle=p.meta["angle"],
                R=v.camera.R,
            )
        tmp.replace(out)
        hashes[name] = digest(out)
        print(
            name,
            row["job"],
            p.meta["angle"],
            v.foreground.sum(),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    write(lock, dict(**spec, cached=hashes, fingerprint=key, fit=FIT, checks=CHECK))
    print("Verified", key, round(time.monotonic() - start, 2), "s")


if __name__ == "__main__":
    build()
