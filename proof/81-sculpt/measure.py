"""Re-read registered GLBs. These are local feature probes, not shape truth."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from sculpt.surface import Surface  # noqa: E402
from sculpt.store import digest  # noqa: E402
from depth.camera import Camera  # noqa: E402
from depth.intervals import Cells, locate  # noqa: E402
from depth.rays import face_geometry  # noqa: E402
from raster import raster  # noqa: E402
import reel  # noqa: E402


def blob(bank, name):
    data = (bank / name).read_bytes()
    if digest(data) != name.split(".")[0]:
        raise ValueError("Different review bytes for " + name)
    return data


def mask(bank, f):
    return cv2.imdecode(np.frombuffer(blob(bank, f["images"]["mask"]), np.uint8), 0) > 0


def conflict(bank, frames, pixels):
    """Ask the existing exact cell test about each foreground ray in the front."""
    front, *others = frames
    y, x = np.nonzero(mask(bank, front))
    out = {}
    for calibration in ["nominalCamera", "camera"]:
        witnesses = [
            Cells.from_mask(Camera(**f[calibration]), mask(bank, f), pixels=pixels)
            for f in others
            if f["used"]
        ]
        states, _ = locate(
            Camera(**front[calibration]), np.column_stack([x, y]), witnesses
        )
        out[calibration] = dict(
            rays=len(x),
            impossible=int((states == 0).sum()),
            uncertain=int((states < 0).sum()),
        )
    return out


def features(bank, doc, mesh):
    subject = doc["subject"]
    frame = doc["frames"][0]
    cam = Camera(**frame["camera"])
    fg = mask(bank, frame)
    h, w = fg.shape
    xy = cam.project(mesh.xyz)
    hits, _, front = raster(xy, mesh.faces, w, h)
    _, _, back = raster(xy * [1, 1, -1], mesh.faces, w, h)
    y, x = np.indices((h, w))
    x = (x - cam.offset[0]) / cam.scale
    y = (cam.offset[1] - y) / cam.scale
    if subject == "gatehouse":
        # Central pier patches, well away from door, roof and windows.
        patch = (abs(x) > 0.3) & (abs(x) < 0.41) & (abs(y + 0.21) < 0.19)
        through = (abs(x) < 0.19) & (abs(y + 0.28) < 0.18)
        windows = (
            (abs(y - 0.22) < 0.055)
            & (abs(x - np.round(x / 0.263) * 0.263) < 0.052)
            & (abs(x) < 0.33)
        )
        panel = (y > 0.12) & (y < 0.32) & (abs(abs(x) - 0.137) < 0.028)
        ok = (hits >= 0) & patch
        z = front[ok]
        normals, _ = face_geometry(mesh.xyz, mesh.faces)
        return dict(
            pierCoverage=float(ok.sum() / patch.sum()),
            pierSpreadMm=float(1000 * np.std(z)),
            pierWithin5deg=float(
                (normals[hits[ok], 2] > np.cos(np.radians(5))).sum() / patch.sum()
            ),
            passageClear=float(np.mean(hits[through] < 0)),
            windowRecessMm=float(
                1000
                * (
                    np.median(front[panel & (hits >= 0)])
                    - np.median(front[windows & (hits >= 0)])
                )
            ),
        )
    if subject == "orla":
        region = (abs(x) > 0.235) & (y > -0.12) & (y < 0.16)
        # Disjoint intervals along +Z have multiple front-facing crossings.
        # Sample foreground column centres on 41 horizontal sections.
        normals, _ = face_geometry(mesh.xyz, mesh.faces)
        t = mesh.faces[normals[:, 2] > 0]

        # Count front intersections via
        # triangle-plane segment crossings, avoiding a silhouette-only score.
        def intersections(height):
            a = mesh.xyz[t]
            v = np.roll(a, -1, axis=1)
            use = (a[:, :, 1] > height) != (v[:, :, 1] > height)
            u, b = a[use], v[use]
            pts = (
                u + (b - u) * ((height - u[:, 1]) / (b[:, 1] - u[:, 1]))[:, None]
            ).reshape(-1, 2, 3)
            row = round(cam.offset[1] - height * cam.scale)
            cols = x[0, region[row] & fg[row]]
            p = pts[:, :, 0]
            return ((cols[:, None] > p.min(1)) & (cols[:, None] < p.max(1))).sum(1)

        crossings = np.concatenate(
            [intersections(ht) for ht in np.linspace(-0.11, 0.15, 41)]
        )
    elif subject == "dragon":
        region = (abs(x) > 0.20) & (y > 0.06)
    else:
        return {}
    rows = region & fg
    covered = rows & (hits >= 0)
    chord = front[covered] + back[covered]
    return dict(
        frontPixels=int(rows.sum()),
        coverage=float(covered.sum() / rows.sum()),
        extra=int(((hits >= 0) & region & ~fg).sum()),
        medianEnvelopeMm=float(np.median(chord) * 1000),
        **(
            dict(
                sampledRays=len(crossings),
                multipleFronts=int((crossings >= 2).sum()),
                noFront=int((crossings == 0).sum()),
            )
            if subject == "orla"
            else {}
        ),
    )


def compare(bank, run):
    subject = run["subject"]
    records = {}
    out = dict(stages=records)
    for label, k in run["builds"].items():
        doc = json.loads(blob(bank, k + ".json"))
        blob(bank, doc["glb"])
        mesh, support = Surface.reload(bank / doc["glb"])
        if doc["stats"]["topology"] != mesh.topology():
            raise ValueError("Different reload")
        if label == "strict" and "nominalCamera" in doc["frames"][0]:
            out["frontConflict"] = {
                str(p): conflict(bank, doc["frames"], p) for p in (0, 2)
            }
            out["cameras"] = [
                dict(
                    name=f["name"],
                    nominal=f["angle"],
                    search=f.get("search"),
                    biasM=f["bias"],
                    depthIoU=f["depthIoU"],
                    normalIoU=f["normalIoU"],
                )
                for f in doc["frames"]
            ]
        rows = doc["stats"]["views"]
        score = {
            f["name"]: [
                round(x, 6)
                for x in (v["iou"], v["depth"]["within"], v["angle"]["within"])
            ]
            for f in doc["frames"]
            for v in [rows[f["name"]]]
        }
        used = [score[f["name"]] for f in doc["frames"] if f["used"]]
        unseen = [score[f["name"]] for f in doc["frames"] if not f["used"]]
        records[label] = dict(
            key=k,
            glb=doc["glb"],
            fitMean=np.mean(used, 0).round(5).tolist(),
            views=score,
            vertices=len(mesh.xyz),
            components=mesh.topology()["components"],
            unsupported=int((support == 0).sum()),
            supplied=int((mesh.prior > 0).sum()),
            probe=features(bank, doc, mesh)
            if subject in ("orla", "gatehouse", "dragon")
            else {},
        )
        if unseen:
            records[label]["withheldMean"] = np.mean(unseen, 0).round(5).tolist()
    if subject == "reel":
        recipe = json.loads((HERE / "reel.json").read_text())
        delta = {}
        for (a, x, _), (b, y, _) in zip(
            reel.observe(recipe), reel.observe(recipe, True), strict=True
        ):
            delta[a.name] = dict(
                mask=int((a.valid != b.valid).sum()),
                depth=int((a.z != b.z).sum()),
                normal=int((a.normal != b.normal).any(2).sum()),
                rgb=int((x != y).any(2).sum()),
            )
        if (
            any(any(delta[k].values()) for k in recipe["fit"])
            or not delta["Axial"]["mask"]
        ):
            raise ValueError("Bore counterexample failed")
        out["twinDifferences"] = delta
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("--home", type=Path, default=ROOT / ".cache/sculpt81")
    args = cli.parse_args()
    runs = [json.loads(line) for line in args.runs.read_text().splitlines()]
    result = {r["subject"]: compare(args.home / "review", r) for r in runs}
    print(json.dumps(result, indent=2, allow_nan=False))
