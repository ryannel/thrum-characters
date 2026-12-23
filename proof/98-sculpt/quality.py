"""Anatomical contact, motion and stretch diagnostics against a fresh Blender load."""

from target import HOME, write
from inspect_master import open_file, evaluated
import argparse
import numpy as np
from harness.contact import crossings


def contacts(v, tri):
    return crossings(v * 0.001, tri)


def zones(pos):
    x, y, z = pos.T
    x = abs(x)
    return np.select(
        [
            y > 1465,
            y > 1370,
            (y > 1130) & (x > 135),
            y > 1120,
            x > 265,
            y > 718,
            y > 580,
            y > 380,
            y > 132,
        ],
        ["head", "neck", "shoulder", "chest", "hands", "hips", "thigh", "knee", "calf"],
        default="foot",
    )


def strains(v, u, tri):
    a, b, c = v[tri].astype(float).transpose(1, 0, 2)
    d, e, f = u[tri].astype(float).transpose(1, 0, 2)

    def X(i, j):
        return (i * j).sum(1)

    def metric(a, b, c):
        x = b - a
        y = c - a
        return X(x, x), X(x, y), X(y, y)

    g, h, k = metric(a, b, c)
    p, q, r = metric(d, e, f)
    det = np.maximum(g * k - h * h, 1.0e-13)
    # Eigenvalues of the reference-metric-normalized deformed triangle.
    tr = (p * k + g * r - 2 * h * q) / det
    disc = np.sqrt(np.maximum(0, tr * tr - 4 * (p * r - q * q) / det))
    return np.sqrt(np.maximum(0, (tr - disc) * 0.5)), np.sqrt(
        np.maximum(0, (tr + disc) * 0.5)
    )


def measure(folder, frames, level=1):
    body, rig = open_file(folder)
    if body.modifiers.get("Sculpt detail"):
        body.modifiers["Sculpt detail"].levels = min(
            level, body.modifiers["Sculpt detail"].total_levels
        )
    v, t, r = evaluated(1)
    tri = t[r == 0]
    z = zones(v[tri].mean(1))
    records = []
    for frame in frames:
        p = evaluated(frame, False)
        low, high = strains(v, p, tri)
        pairs = contacts(p, tri)
        report = {}
        for name in sorted(set(z)):
            region = z == name
            report[str(name)] = dict(
                count=int(region.sum()),
                crossing=int(region[pairs[:, 0]].sum()),
                narrow=int((low[region] < 0.44).sum()),
                stretch=int((high[region] > 1.65).sum()),
                p01=round(float(np.percentile(low[region], 1)), 3),
                p99=round(float(np.percentile(high[region], 99)), 3),
            )
        print(
            frame,
            len(pairs),
            int((low < 0.44).sum()),
            int((high > 1.65).sum()),
            {
                k: [a["crossing"], a["narrow"], a["stretch"]]
                for k, a in report.items()
                if a["crossing"] + a["narrow"] + a["stretch"]
            },
            flush=True,
        )
        records.append(dict(frame=frame, report=report))
    write(
        folder / ("contact.json" if level == 1 else f"contact-L{level}.json"),
        dict(level=level, frames=records),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", default="block")
    cli.add_argument("--frames", nargs="+", type=int, default=[1, 17, 43, 76, 97, 145])
    cli.add_argument("--level", type=int, default=1)
    args = cli.parse_args()
    measure(HOME / args.label, args.frames, args.level)
