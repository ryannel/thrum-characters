"""Mount the fitted feet on the continuous hierarchy and transport the hinge."""

import argparse
import shutil
import time
import numpy as np
from target import SUBJECT, HOME, FIT, digest, write, read
from base import triangles
from harness.elastic import all_halves
from harness.contact import crossings
from harness.surface import ratio
from harness.pads import anchors, contact, crowd, plates, perimeter, domes
from harness.nails import nail_faces
from multires import refinement
from multires import limit
from soles import report, surface, lenses, studio
from bind import load
from studio import save, render, board


def region(n, q, ids):
    remap = np.full(n, -1)
    remap[ids] = np.arange(len(ids))
    take = (remap[q] >= 0).all(1)
    sub = remap[q[take]]
    names = np.zeros(len(q), int)
    for i, faces in enumerate(sum(nail_faces("toenails").values(), [])):
        names[faces] = i + 1
    if np.count_nonzero(names[~take]):
        raise ValueError("Missing distal nail")
    return sub, names[take]


def pressure(v, floor, p, level):
    y = v.copy()
    if p > 0:
        elasticity = (0.27, 0.17, 0.13, 0.13, 0.13)[level]
        y[:, 1] = contact(y[:, 1], floor, p, elasticity)
    return y


def relative_area(v, x, q):
    # Bound peak allocations when the skin is at subdivision level four.
    return float(
        min(
            ratio(v, x, all_halves(q[i : i + 50000])).min()
            for i in range(0, len(q), 50000)
        )
    )


def look(versions, q):
    rows = []
    for turn, tilt, lit in [(12, 19, -64), (10, 59, 48), (-57, 37, -37)]:
        row = []
        for v in versions:
            row.append(
                render(
                    v * 1e3,
                    triangles(q),
                    [90, 16, 177],
                    span=61 if tilt < 28 else 85,
                    yaw=turn,
                    pitch=tilt,
                    light=lit,
                    size=(820, 364),
                )
            )
        rows.append(row)
    return board(
        rows,
        ["Incoming", "Registered", "Loaded with nail folds"],
        title=f"{SUBJECT.title}           •       Changing incidence and light",
    )


def footprint(v, q, ground):
    # One value per triangle in the orthogonal projection. Return area in cm².
    t = triangles(q)
    p = v[t]
    area = 0.5 * np.abs(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 1])
    h = p[:, :, 1].mean(1) - ground
    return {
        str(d): round(float(area[h <= d * 0.001].sum() * 1.0e4), 2)
        for d in (0.1, 0.25, 0.5, 1.0)
    }


def run(
    label,
    source="levelled",
    fit="soles8",
    pressure_mm=1.5,
    spread_mm=1.65,
    nails=0.97,
    dome=False,
    levels=4,
    preview=False,
):
    started = time.monotonic()
    options = locals().copy()
    out, src, model = [HOME / k for k in (label, source, fit)]
    if (
        out in (src, model)
        or levels not in (2, 3, 4)
        or min(pressure_mm, spread_mm, nails) < 0
    ):
        raise ValueError("Check hierarchy parameters")
    stamp = read(model / "foot.json")
    if stamp["parent"] != digest(src / "level0.npz") or stamp["sha256"] != digest(
        model / "base.npz"
    ):
        raise ValueError("Different capture or stale fit")
    options.pop("started")
    out.mkdir(exist_ok=True, parents=True)
    stats = dict(options=options, fit=stamp["sha256"], parents={}, tests={})
    p = pressure_mm * 0.001
    floor = stamp["floor"]
    ground = floor + 0.855 * p
    stats["ground"] = ground
    h = np.load(model / "base.npz")
    ids = h["idx"]
    displacement = h["d"]
    w = h["fields"]
    old = sub = transport = extra = mark = None
    for i in range(levels + 1):
        file = f"level{i}.npz"
        layer = dict(np.load(src / file))
        parent = layer["q"]
        stats["parents"][file] = digest(src / file)
        if i:
            ids, sub, op = refinement(old, parent, ids, sub)
            fields = np.column_stack([displacement, transport, extra, w])
            raw = op @ fields
            displacement, transport, extra, w = (
                raw[:, :3],
                raw[:, 3:6],
                raw[:, 6:9],
                raw[:, 9:],
            )
            mark = np.repeat(mark, 4)
        else:
            sub, mark = region(len(layer["v"]), parent, ids)
            extra = np.zeros_like(displacement)
            transport = extra
        old = parent
        v = layer["v"][ids]
        x = v + displacement
        y = pressure(x, floor, p, i)
        if i == 2 and spread_mm:
            extra = crowd(limit(y, sub), sub, w, spread=spread_mm * 0.001)
        y += extra
        if i == levels and nails:
            y += (domes if dome else plates)(limit(y, sub), sub, mark, nails)
        move = y - v
        border = perimeter(sub)
        if abs(move[border]).max() > 1.0e-10:
            raise ValueError("Movement reached an open border")
        if i == 0:
            with np.load(src / "joints.npz") as rig:
                moved = anchors(v, move, rig)
                stats["toe_shift_mm"] = {
                    k: ((moved[k] - rig[k]) * 1.0e3).round(3).tolist()
                    for k in rig
                    if k.endswith("ToeBase")
                }
            if not preview:
                np.savez(out / "joints.npz", **moved)
            layer["ground"] = ground
        scaled = limit(y, sub)
        checks = report(scaled, sub, w, ground)
        checks["raw"] = len(crossings(y, triangles(sub)))
        checks["minimum_signed_area"] = relative_area(v, y, sub)
        checks["limit_minimum_signed_area"] = relative_area(limit(v, sub), scaled, sub)
        checks["contact_cm2"] = footprint(scaled, sub, ground)
        stats["tests"][str(i)] = checks
        print(i, round(time.monotonic() - started, 1), checks, flush=True)
        if (
            checks["contacts"]
            or checks["raw"]
            or min(checks["minimum_signed_area"], checks["limit_minimum_signed_area"])
            < 0.20
        ):
            write(out / "rejected.json", stats)
            raise ValueError("Foot safety check failed")
        if i == 2:
            fit_model, c = load()
            comparison, preview_board = surface(
                limit(v, sub), scaled, sub, list(lenses(fit_model, c, FIT))
            )
            save(preview_board, out / "registration.jpg")
            stats["metrics"] = comparison
            stats["mean"] = (
                np.mean(
                    [
                        [[a["iou"], a["degrees"][0]] for a in row]
                        for row in comparison.values()
                    ],
                    axis=0,
                )
                .round(5)
                .tolist()
            )
        if i == levels:
            save(look([limit(v, sub), limit(x, sub), scaled], sub), out / "pads.jpg")
            save(studio(limit(v, sub), scaled, sub), out / "angles.jpg")
        if not preview:
            layer["delta"][ids] += move - transport
            layer["v"][ids] = y
            np.savez(out / file, **layer)
        transport = move
    for name in ("face.npz", "oral.npz", "blink.npz", "joints.npz"):
        stats["parents"][name] = digest(src / name)
        if name != "joints.npz" and not preview:
            shutil.copyfile(src / name, out / name)
    if not preview:
        stats["sha256"] = digest(out / file)
    stats["seconds"] = time.monotonic() - started
    write(out / "plant.json", stats)
    print("seconds", stats["seconds"], "mean", stats["mean"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--source", default="levelled")
    cli.add_argument("--fit", default="soles8")
    cli.add_argument("--levels", type=int, default=4)
    cli.add_argument("--preview", action="store_true")
    cli.add_argument("--dome", action="store_true")
    cli.add_argument("--pressure-mm", type=float, default=1.5)
    cli.add_argument("--spread-mm", type=float, default=1.65)
    cli.add_argument("--nails", type=float, default=0.97)
    run(**vars(cli.parse_args()))
