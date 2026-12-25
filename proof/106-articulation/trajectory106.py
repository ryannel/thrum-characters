"""Compare live controls and straight vertex interpolation over the same performed interval."""

import argparse
from time import monotonic
import numpy as np
from cache100 import ROOT, valid
from target import read, write, digest, HOME, SUBJECT
from passage import sequence, blend, aim, FPS
from path_probe import surface
from perform import setup, change
from inspection.contacts import Contacts

OUT = ROOT / ".cache/review106"


def localize(start, finish, t, wrong, steps=4096):
    """Independently test static triangle pairs on the suspect linear path."""
    from harness.separation import axes

    if not len(wrong):
        return None
    if len(wrong) > 512:
        raise ValueError("Too many suspect pairs for localization")
    ids = t[wrong]
    begin = start[ids]
    end = finish[ids]
    xs = np.linspace(0.0, 1.0, steps + 1)
    margin = []
    for block in np.array_split(xs, 1 + len(xs) * len(wrong) // 4096):
        geom = begin + block[:, None, None, None, None] * (end - begin)
        a, b = geom.reshape(-1, 2, 3, 3).transpose(1, 0, 2, 3)
        _, gaps = axes(a, b)
        margin.extend(gaps.reshape(len(block), -1).tolist())
    margin = np.array(margin)
    if not np.isfinite(margin).all():
        raise ValueError("Degenerate triangles")
    focus = margin.min(1)
    witnesses = np.flatnonzero(focus < 0.0)
    i, j = np.unravel_index(margin.argmin(), margin.shape)
    return dict(
        steps=steps,
        t=xs[i],
        minimum=float(margin[i, j]),
        per_pair=margin.min(0).tolist(),
        first=float(xs[witnesses[0]]) if len(witnesses) else None,
        last=float(xs[witnesses[-1]]) if len(witnesses) else None,
        pair=wrong[j].tolist(),
        count=len(witnesses),
        separating_axis=focus.tolist(),
    )


def measure(master, index, level, steps):
    root = HOME / valid(master)
    sha = digest(root / SUBJECT.blend)
    if sha != read(root / "master.json")["sha256"]:
        raise ValueError("Check file")
    recipe = read(root / "recipes.json")
    frames = list(sequence(recipe["actions"]))
    if not 0 <= index < len(frames) - 1 or not 1 <= steps <= 256:
        raise ValueError("Check interval and substeps")
    prev, _, a = frames[index]
    after, _, b = frames[index + 1]
    keys, rig, *_ = setup(root, level)
    ix, t, part, arch = surface(keys)

    def sample(u):
        ctrl = blend(a, b, u)
        aim(rig, ctrl)
        return change(keys, ctrl)[ix].astype(float)

    start = sample(0.0)
    finish = sample(1.0)
    with Contacts(start, t) as tree:
        pairs = tree.pairs(start, finish)
        wrong = pairs[arch.keep(pairs)]
        ids = np.unique(t[wrong])
        rows = []
        positions = []
        last = last_line = None
        for j in range(steps + 1):
            u = j / steps
            actual = start if j == 0 else finish if j == steps else sample(u)
            line = start * (1.0 - u) + finish * u
            error = np.linalg.norm(actual - line, axis=1)
            live = arch.groups(tree.pairs(actual))
            drawn = arch.groups(tree.pairs(line))
            between = arch.groups(tree.pairs(last, actual)) if j else {}
            straight = arch.groups(tree.pairs(last_line, line)) if j else {}
            row = dict(
                u=u,
                rig=live,
                line=drawn,
                rig_sweep=between,
                line_sweep=straight,
                deviation=float(error.max()),
                at_contact=float(error[ids].max()) if len(ids) else None,
            )
            rows.append(row)
            positions.append(actual)
            last, last_line = actual, line
        # Same trajectory with additional *rig* keys at uniform subframes.
        rates = {}
        for stride in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
            if steps % stride:
                continue
            bad = []
            jump = steps // stride
            for j in range(stride):
                lo = j * jump
                hi = (j + 1) * jump
                hit = arch.groups(tree.pairs(positions[lo], positions[hi]))
                if hit:
                    bad.append(dict(i=j, hit=hit))
            rates[str(stride)] = bad
    counts = {
        k: sum(bool(r[k]) for r in rows)
        for k in ("rig", "line", "rig_sweep", "line_sweep")
    }
    extent = np.stack([start[ids], finish[ids]]).tolist() if len(ids) else []
    return dict(
        master=master,
        file=sha,
        recipe=digest(root / "recipes.json"),
        source=[prev, after],
        index=index,
        level=level,
        steps=steps,
        fps=FPS,
        topology="neutral",
        full=arch.groups(pairs),
        witness=localize(start, finish, t, wrong),
        substeps=rows,
        counts=counts,
        rates=rates,
        vertices=ix[ids].tolist(),
        bounds=extent,
    )


def run(tag, masters, index=55, steps=32, levels=(0,)):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    rows = []
    for level in levels:
        for master in masters:
            d = measure(master, index, level, steps)
            print(
                master,
                level,
                d["counts"],
                d["full"],
                {k: len(v) for k, v in d["rates"].items()},
                round(max(r["deviation"] for r in d["substeps"]), 5),
                max((r["at_contact"] or 0.0) for r in d["substeps"]),
                flush=True,
            )
            rows.append(d)
    write(out / "samples.json", dict(rows=rows, seconds=round(monotonic() - start, 2)))
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("masters", nargs="+")
    cli.add_argument("--index", type=int, default=55)
    cli.add_argument("--steps", type=int, default=32)
    cli.add_argument("--levels", nargs="+", type=int, default=[0])
    run(**vars(cli.parse_args()))
