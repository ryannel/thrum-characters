"""Audit choices on the original camera hypotheses, before fitting a sculpt."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import cv2

from assessment import read, require, sha
from make_heads import CACHE_ROOT, ROOT, name
from bearing import corrections

sys.path.insert(0, str(ROOT / "pipeline"))


def audit(person, seed):
    root = CACHE_ROOT / "sheets" / person / f"{seed}-clean"
    source = read(root / "source.json")
    native = root / "native/registration.json"
    original = root / "registered/cameras.json"
    require(source["name"] == person and int(source["seed"]) == seed, "Different sheet")
    require(source["registration"] == sha(native), "Different registration")
    require(read(native)["calibration"] == sha(original), "Different starting pose")
    s = SimpleNamespace(path=root / "input", cal=root / "registered", reg=read(original))
    require(s.reg["pack"] == sha(s.path / "source.json"), "Different input pack")
    log = {}
    updates = corrections(s, log=log)
    angles = {}
    for key in ("above", "below"):
        old = s.reg["views"][key]["pose"]
        angle = log[key]["selected"] if key in log else old
        angles[key] = dict(before=old, after=angle, reconsidered=key in log)
        print(person, key, f"{old[4]:.2f} -> {angle[4]:.2f}", flush=True)
    return dict(sheet=source["sheet"], original=sha(original),
                angles=angles, evidence=log, updates=updates)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("people", type=name, nargs="+")
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    require(len(set(args.people)) == len(args.people), "Repeated subject")
    cv2.setNumThreads(1)
    rows = {p: audit(p, args.seed) for p in args.people}
    require(len({r["sheet"] for r in rows.values()}) == len(rows), "Repeated source")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
