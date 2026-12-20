"""Preserve the first rated joined fit for comparison on the same live plate.

Only the two checked ten-camera exports are pinned. The incremental stages in
/work always follow the current recipe. The pin is immutable and is never
eligible to become the active result.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from assessment import evaluate, verify_mesh, require
from make_heads import CACHE_ROOT, name
from mesh_store import reader
from serve import history


def pin(person, seed, parent, refined, source=None):
    root = CACHE_ROOT / "sheets" / person / f"{seed}-clean"
    web = root / "live"
    path = web / "first-steps.json"
    series = history((source or web) / "work-steps.json", full=True)
    records = series["steps"][-2:]
    require([row["stage"] for row in records] == [10, 11] and records[1]["refined"],
            "Expected two completed ten-view builds")
    for tag, row in zip((parent, refined), records, strict=True):
        evaluate(person, seed, tag, [10])
        _, card = verify_mesh(root, root / f"{tag}-10/sculpt", person, seed, 10)
        require(all(card[k] == row[k] for k in ("key","solverKey","cameras","range","sheet","neutralGlb")),
                "Different build in the viewer")
        require(row["sheet"] == series["sheet"], "Different input sheet")
        with reader(web / (card["key"] + ".bin")) as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest()[:16] == card["key"],
                    "Changed viewer bytes")
        row["firstFit"] = True
    records[0].pop("changes", None)
    data = dict(series, steps=records, active=False, current="First fit · Archived")
    if path.exists():
        require(json.loads(path.read_bytes()) == data, "First fit already exists. Keep it unchanged.")
        return
    with NamedTemporaryFile("w", dir=web, delete=False) as f:
        json.dump(data, f, allow_nan=False, separators=(",",":"))
        tmp = Path(f.name)
    try:
        # Never replace an existing pin, even in concurrent builds.
        path.hardlink_to(tmp)
    finally:
        tmp.unlink()
    print(person, "pinned", *(row["key"] for row in records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("person", type=name)
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument("--parent", type=name, required=True)
    cli.add_argument("--refined", type=name, required=True)
    cli.add_argument("--source", type=Path)
    opt = cli.parse_args()
    pin(opt.person, opt.seed, opt.parent, opt.refined, opt.source)
