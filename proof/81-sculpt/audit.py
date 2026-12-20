"""Verify saved images and compare native and browser coverage on every camera."""

import argparse
import json
from pathlib import Path
import subprocess
from measure import HERE, ROOT, Camera, Surface, blob, digest, mask, raster


def audit(home):
    bank = home / "review"
    images, exports = set(), set()
    jobs = []
    records = 0
    for path in sorted((bank / "catalog").glob("*.json")):
        entry = json.loads(blob(bank, path.name))
        if json.loads(path.read_bytes())["key"] != path.stem:
            raise ValueError("Wrong index " + path.name)
        records += 1
        for f in entry["frames"]:
            for name in f["images"].values():
                if name not in images:
                    blob(bank, name)
                    images.add(name)
        pair = (entry["glb"], entry["registration"])
        if pair in exports:
            continue
        exports.add(pair)
        blob(bank, entry["glb"])
        mesh, _ = Surface.reload(bank / entry["glb"])
        if mesh.topology() != entry["stats"]["topology"]:
            raise ValueError("Topology mismatch " + path.name)
        hashes = {}
        for f in entry["frames"]:
            ref = mask(bank, f)
            p = Camera(**f["camera"]).project(mesh.xyz)
            covered = raster(p, mesh.faces, *ref.shape[::-1])[0] >= 0
            scores = entry["stats"]["views"][f["name"]]
            if (ref & ~covered).sum() != scores["missed"] or (
                ~ref & covered
            ).sum() != scores["outside"]:
                raise ValueError("Coverage mismatch " + path.name + " " + f["name"])
            hashes[f["name"]] = digest(covered.tobytes())
        job = dict(
            subject=entry["subject"],
            builds={entry["stage"]: path.stem},
            issues=[],
            masks=hashes,
        )
        jobs.append(json.dumps(job))
    if not jobs:
        raise ValueError("No registered records in " + str(bank))
    verified = subprocess.run(
        ["node", HERE / "validate.mjs", "-", home],
        input="\n".join(jobs),
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return dict(records=records, images=len(images), **json.loads(verified.stdout))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path, default=ROOT / ".cache/sculpt81")
    print(json.dumps(audit(cli.parse_args().home)))
