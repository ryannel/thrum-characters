"""Test conditional volume transfer on deletion controls of the six fitting views."""

import argparse
import time
import numpy as np
from base import triangles
from harness.infill import measure, queries, extend
from harness.contact import crossings
from harness.surface import ratio, dot
from multires import limit
from prior import generated
from target import HOME, digest, read, write
from volume import support
from withhold import read_bank, show, test
from studio import save, board, surface_normals


def aligned(info, size=1024):
    v, f = generated("body", size)
    r = np.array(info["rotation"]).T
    return (v @ r) * info["scale"] + info["offset"], surface_normals(v, f) @ r


def group(z, v, gate, meta, size=1024):
    k = str(size)
    q = z["q"]
    before = z["gap" + k] - dot(v - z["v"], gate.n)
    yield "static", before, z["conf" + k]
    solid, sn = aligned(meta["mesh"][k]["fit"], size)
    correction, w, area = support(v, q, solid, sn, z["free"])
    yield "rematch", correction, w
    delta = queries(v, q, solid, sn, gate)
    correction, w, _ = support(v + delta, q, solid, sn, z["free"])
    yield "aligned", correction, w


def run(label, tag="guard", gain=1.0, radius=0.016, lock=1.0, size=1024, unsafe=False):
    out = HOME / label
    t = time.monotonic()
    z, obs, hold = read_bank(out)
    q = z["q"]
    source = out / "trial-maps.npz"
    v = np.load(source)["v"]
    meta = read(out / "input.json")
    report = dict(
        subset=digest(out / "input.json"),
        baseline=digest(source),
        gain=gain,
        radius=radius,
        lock=lock,
        size=size,
        methods={},
    )
    m = measure(v, q, z["free"], obs, guard=not unsafe)
    report["guard"] = not unsafe
    report["missing_area"] = float(
        (m.missing * m.movable * (1 - m.protected)) @ m.area / m.area.sum()
    )
    samples = [v]
    for name, gap, w in group(z, v, m, meta, size):
        y, d = extend(v, q, m, gap, w, gain, lock, radius)
        entry = test(y, q, obs, hold)
        move = np.linalg.norm(y - v, axis=1) * 1000
        entry["displacement_mm"] = (
            np.percentile(move, [50, 90, 99, 100]).round(4).tolist()
        )
        entry["affected_fraction"] = float(m.area[move > 0.3].sum() / m.area.sum())
        entry["strong_change"] = float(move[m.missing == 0].max(initial=0.0))
        entry["border_change"] = float(move[m.protected == 1].max(initial=0.0))
        entry["contacts"] = len(crossings(y, triangles(q)))
        entry["limit_contacts"] = len(crossings(limit(y, q), triangles(q)))
        entry["area_ratio"] = float(ratio(v, y, triangles(q)).min())
        np.savez(
            out / (tag + "-" + name + ".npz"),
            v=y,
            q=q,
            delta=y - v,
            miss=m.missing,
            free=m.movable,
            contour=m.protected,
            gap=gap,
            conf=w,
        )
        print(
            name,
            entry["training"],
            entry["testing"],
            entry["displacement_mm"],
            flush=True,
        )
        samples.append(y)
        report["methods"][name] = entry
    title = (
        "ORLA     /     E           •       Occluded support     /     "
        + "   ".join(o.view.name for o in obs)
    )
    rows = [
        [show(y, q, frame) for y in samples]
        for frame in [(38, -7, -51), (-89, 3, 56), (158, 4, -35)]
    ]
    save(
        board(
            rows,
            ["Maps", "Earlier field", "New distances", "Pose compensated"],
            title=title,
        ),
        out / (tag + ".jpg"),
        2000,
    )
    report["seconds"] = time.monotonic() - t
    write(out / (tag + ".json"), report)
    print("seconds", report["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--tag", default="guard")
    cli.add_argument("--gain", type=float, default=1.0)
    cli.add_argument("--radius", type=float, default=0.016)
    cli.add_argument("--lock", type=float, default=1.0)
    cli.add_argument("--size", type=int, choices=(512, 1024), default=1024)
    cli.add_argument(
        "--unsafe",
        action="store_true",
        help="Reproduce the unguarded comparison in this study",
    )
    run(**vars(cli.parse_args()))
