"""Evaluate registered local refinements back onto one uninterrupted quad hierarchy."""

from target import HOME, write, digest
from hand_folds import detail as hand_relief, propagate
from base import triangles, catmull
from harness.contact import crossings
from harness.surface import ratio
import numpy as np
import argparse
import time
import shutil


def refinement(q, refined, ids, sub):
    """Match child patch IDs by ordered parent faces. A coincident point need not be a weld."""
    inv = np.full(q.max() + 1, -1)
    inv[ids] = np.arange(len(ids))
    tag = (inv[q] >= 0).all(1)
    if not np.array_equal(inv[q[tag]], sub):
        raise ValueError("Check surface chart")
    op, quad = catmull(len(ids), sub)
    refined_ids = refined.reshape(-1, 4, 4)[tag].ravel()
    chosen = np.empty(op.shape[0], int)
    chosen[quad.ravel()] = refined_ids
    if not np.array_equal(chosen[quad.ravel()], refined_ids) or len(
        np.unique(chosen)
    ) != len(chosen):
        raise ValueError("Changed topology at a weld")
    return chosen, quad, op


def advance(s, q, refined):
    chosen, quad, op = refinement(q, refined, s["idx"], s["q"])
    return dict(propagate(s, op), idx=chosen, q=quad)


def hands(samples, v, amount=1.0):
    idx, q = samples["idx"], samples["q"]
    before = v[idx]
    n, base, d = hand_relief(before, q, samples)
    motion = base + n * (d * amount)[:, None]
    # The patch has empty border rings, including after propagation.
    pairs = np.sort(np.stack([q, np.roll(q, 1, 1)], -1).reshape(-1, 2), 1)
    edges, hits = np.unique(pairs, axis=0, return_counts=True)
    boundary = edges[hits == 1].ravel()
    if np.max(abs(motion[boundary])) > 0.000002:
        raise ValueError("Patch edge has nonzero motion")
    tri = triangles(q)
    after = before + motion
    r = ratio(before, after, tri)
    count = int(len(crossings(after, tri)))
    stats = dict(
        vertices=len(before),
        minimum_area=float(r.min()),
        contacts=count,
        displacement_mm=np.percentile(
            np.linalg.norm(motion, axis=1) * 1000, [50, 90, 99, 100]
        )
        .round(5)
        .tolist(),
    )
    print(stats, flush=True)
    if count or r.min() < 0.25:
        raise ValueError("Reject foldovers")
    v[idx] = after
    return stats


def assemble(source, out, fold, levels, amount):
    if out == source or levels not in (2, 3, 4):
        raise ValueError("Use a fresh destination and 2–4 levels")
    out.mkdir(exist_ok=True, parents=True)
    report = dict(
        source=source.name, parents={}, levels=levels, hands=fold.name, amount=amount
    )
    t = time.monotonic()
    fields = {side: dict(np.load(fold / (side + ".npz"))) for side in ("Left", "Right")}
    for name in ("joints.npz", "face.npz", "oral.npz", "blink.npz"):
        if (source / name).is_file():
            shutil.copyfile(source / name, out / name)
            report["parents"][name] = digest(source / name)
    for i in range(3):
        file = f"level{i}.npz"
        if i < levels:
            shutil.copyfile(source / file, out / file)
        report["parents"][file] = digest(source / file)
    old = np.load(source / "level1.npz")["q"]
    layer = np.load(source / "level2.npz")
    q = layer["q"]
    v = layer["v"]
    base = v - layer["delta"]
    for i in range(2, levels + 1):
        if i > 2:
            old = q
            op, q = catmull(len(v), q)
            v = op @ v
            del op
            base = v.copy()
            parent = source / f"level{i}.npz"
            if parent.exists():
                with np.load(parent, allow_pickle=False) as inherited:
                    if not np.array_equal(inherited["q"], q):
                        raise ValueError(f"Different topology in {parent.name}")
                    v += inherited["delta"]
                    if not np.allclose(v, inherited["v"], atol=1e-8, rtol=0):
                        raise ValueError(f"Stale refinement in {parent.name}")
                report["parents"][parent.name] = digest(parent)
        fields = {side: advance(d, old, q) for side, d in fields.items()}
        if i == levels:
            report["fingers"] = {
                side: hands(d, v, amount) for side, d in fields.items()
            }
        np.savez(out / f"level{i}.npz", v=v, q=q, delta=v - base)
        print(i, len(v), len(q), "elapsed", round(time.monotonic() - t, 1), flush=True)
    report["seconds"] = round(time.monotonic() - t, 2)
    report["sha256"] = digest(out / f"level{levels}.npz")
    write(out / "assembly.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="cap")
    cli.add_argument("--label", required=True)
    cli.add_argument("--fold", default="crease4")
    cli.add_argument("--levels", type=int, default=3)
    cli.add_argument("--amount", type=float, default=1.0)
    args = cli.parse_args()
    assemble(
        HOME / args.source,
        HOME / args.label,
        HOME / args.fold,
        args.levels,
        args.amount,
    )
