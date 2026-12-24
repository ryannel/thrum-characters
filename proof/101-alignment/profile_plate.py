"""Audit fixed neutral lens alternatives on the reloaded character and two-way ear projection."""

from time import monotonic
import argparse
import numpy as np
from PIL import Image
from archive101 import CACHE
from profile_check import lenses
from target import read, write, HOME, SUBJECT, digest
from cache100 import valid, proof, verify
from face_angles import observed, recorded
from perform_views import Face
from perform import change
from pose_seed import parts
from ears100 import site, update
from harness.profile_anchor import consensus
from inspection.plane import Plane
from inspection.projection import draw
from plates import clay
from windows import sheet
from conform import LID, mirror


def resite(tag, records, previous="aural"):
    cams = lenses(tag, records)
    receipt = read(CACHE / valid(tag) / "trial.json")
    path = HOME / valid(receipt["geometry"]) / "initial.npz"
    with np.load(path) as a:
        v, q = a["v"], a["q"]
    old = HOME / valid(previous) / "initial.npz"
    with np.load(old) as a:
        if not np.array_equal(a["q"], q):
            raise ValueError("Topology mismatch")
        src = a["v"]
    probes = {}
    for k, c in cams.items():
        anchor = site(v, k)
        s = receipt["sides"][k]
        row = s["candidates"][s["selected"]]["ear"]
        if row["corr"] < 0.28:
            raise ValueError("Unreliable ear measurement")
        J = c.differential(anchor[None] * 1e3)[0, :, 1:]
        pitch = recorded(records)[0]["records"][k]["pitch"]
        if np.linalg.cond(J) > 2.0:
            raise ValueError("Both profiles required")
        d = np.linalg.solve(pitch * J, row["shift"])
        probes[k] = dict(
            anchor=anchor.tolist(), mm=d.tolist(), corr=row["corr"], scale=row["scale"]
        )
    fitted = consensus(probes)
    out, check = update(v, q, fitted, 0.92)
    if any(check["contacts"]) or check["min_area"] < 0.32:
        raise ValueError("Ear correction failure")
    return 1000.0 * (out - src), dict(
        fitted=fitted, probes=probes, check=check, previous=digest(old)
    )


def render(tag, master, label, records="angles"):
    t = monotonic()
    spec, data, cams = recorded(records)
    f = Face(master, records)
    n = len(f.rest)
    # perform.setup crops triangles at a fixed depth for a frontal inspection.
    # Reload connectivity before looking through a side camera.
    from inspect_master import evaluated

    _, f.t, f.r = evaluated(1)
    part = parts(f)
    src = HOME / master / SUBJECT.blend
    sha = digest(src)
    if read(src.parent / "master.json")["sha256"] != sha:
        raise ValueError("Check master")
    corr, report = resite(tag, records)
    lens = lenses(tag, records)
    report.update(tag=tag, master=master, sha=sha, records=records, views={})
    anchor = data["limit"][[474, 493]].mean(0)
    print("ear offset", report["fitted"])
    rows = []
    for name in ("left", "right"):
        r = spec["records"][name]
        if verify(r["rest"])["sha"] != r["photo"]:
            raise ValueError("Source changed")
        base = cams[name]
        alt = lens[name]
        ctr = base.project(anchor + [0.0, 33.0, -60.0])[:2]
        plane = Plane(ctr, r["pitch"], (760, 710), 180 / 760)
        row = observed(records, "smile")[name]
        for k, rgb, warp, state in [
            ("Rest", np.asarray(proof(r["rest"])), np.eye(2, 3), {}),
            (
                "Smile",
                np.asarray(proof(row["key"])),
                np.array(row["warp"]),
                f.rec["actions"]["smile"]["controls"],
            ),
        ]:
            v = change(f.keys, state) + f.origin
            cells = [Image.fromarray(plane.photo(rgb, warp))]
            metrics = []
            for c, correct in [(base, False), (alt, False), (alt, True)]:
                p = v.copy()
                p[:n] = f.L @ (p[:n] + (corr if correct else 0))
                im = draw(c, plane, p, f.t, part)
                eye = (im.part >= 2) & (im.part <= 4)
                near = eye & (im.sample(p, f.t)[:, :, 0] * c.R[2, 0] > 0)
                a = near & (im.part == 4)
                metrics.append(
                    dict(
                        eye_mm2=float(near.sum() * plane.step**2),
                        far_mm2=float((eye & ~near).sum() * plane.step**2),
                        pupil_mm2=float(a.sum() * plane.step**2),
                    )
                )
                cells.append(clay(im, plane.step, -42 if name == "left" else 42))
            report["views"][name + "_" + k] = metrics
            print(name, k, np.round([list(m.values()) for m in metrics], 1).tolist())
            rows.append((name + "   /   " + k, cells))
    sheet(label, ["Source", "Existing", "Recalibrated", "Ear refit"], rows, 378)
    report["seconds"] = monotonic() - t
    write(CACHE / (valid(label) + ".json"), report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--records", default="angles")
    render(**vars(cli.parse_args()))
