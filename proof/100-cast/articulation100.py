"""Motion sweep on the reloaded master. No isolated corrective is a performance."""

import argparse
from time import monotonic
import numpy as np
from target import HOME, SUBJECT, write, read, digest
from cache100 import valid
from perform import setup, change, actions, openings
from interior import components
from master import AXES


def blend(a, b, t):
    return {k: (1 - t) * a.get(k, 0) + t * b.get(k, 0) for k in sorted(set(a) | set(b))}


def arrangements(controls, recipes, steps=4, extra=False):
    for k, value in actions().items():
        yield "stock/" + k, value
    for name in controls:
        if not name.startswith(
            ("mouth", "jaw", "tongue", "cheek", "nose", "eye", "brow")
        ):
            continue
        row = {name: 1.0}
        if name == "tongueOut":
            row["jawOpen"] = 0.68
        if name == "mouthClose":
            row["jawOpen"] = 1.0
        yield "control/" + name, row
    targets = {
        k: x["controls"]
        for k, x in recipes["actions"].items()
        if k not in ("seal", "blink")
    }
    keys = list(targets)
    for i, k in enumerate(keys):
        before = keys[i - 1]
        for j in range(1, steps + 1):
            t = j / steps
            yield f"pose/{k}/{t:g}", blend({}, targets[k], t)
            if t < 1:
                yield f"between/{before}-{k}/{t:g}", blend(
                    targets[before], targets[k], t
                )
    if extra:
        for i, k in enumerate(keys):
            for l in keys[i + 1 :]:
                if l != keys[(i + 1) % len(keys)] and not (i == 0 and l == keys[-1]):
                    for j in range(1, steps):
                        yield f"between/{k}-{l}/{j/steps:g}", blend(
                            targets[k], targets[l], j / steps
                        )
        for key in controls:
            if key.startswith(("mouth", "jaw")):
                for t in (0.33, 0.66):
                    yield f"partial/{key}/{t:g}", blend(
                        {},
                        {key: 1.0, **({"jawOpen": 1.0} if key == "mouthClose" else {})},
                        t,
                    )


def audit(label, level, steps=4, extra=False):
    start = monotonic()
    folder = HOME / valid(label)
    rec = read(folder / "recipes.json")
    keys, rig, v, t, r = setup(folder, level)
    body = np.unique(t[np.isin(r, [4, 6])])
    import bpy

    teeth = bpy.data.objects["Teeth"]
    jaw = teeth.vertex_groups["Jaw"].index
    low = np.array(
        [
            any(o.group == jaw and o.weight > 0.5 for o in vert.groups)
            for vert in teeth.data.vertices
        ]
    )
    if len(body) != len(low):
        raise ValueError("Check evaluation order")
    results = {}
    failures = []
    controls = [k.name for k in keys]
    for name, row in arrangements(controls, rec, steps, extra):
        if not set(row).issubset(controls):
            raise ValueError(f"{name} unknown channel")
        p = change(keys, row)
        hits, pairs = components(p, t, r)
        pixels = openings(p, t, r, v) if name.startswith(("pose/", "stock/")) else []
        mat = np.array(
            rig.pose.bones["Jaw"].matrix @ rig.data.bones["Jaw"].matrix_local.inverted()
        )
        hi = body[~low]
        lo = body[low]
        expected = (v[lo] @ AXES.T @ mat[:3, :3].T + mat[:3, 3] * 1000.0) @ AXES
        err = np.array(
            [
                np.linalg.norm(p[hi] - v[hi], axis=1).max(),
                np.linalg.norm(p[lo] - expected, axis=1).max(),
            ]
        )
        if max(err) > 0.005 or hits:
            print(name, hits, err.round(4), flush=True)
            failures.append(name)
        results[name] = dict(contacts=hits, areas=pixels, arch_error=err.tolist())
    report = dict(
        level=level,
        steps=steps,
        extra=extra,
        source=digest(folder / SUBJECT.blend),
        records=results,
        failures=failures,
        seconds=round(monotonic() - start, 2),
    )
    suffix = "full" if extra else "base"
    write(folder / f"articulation_{suffix}{level}.json", report)
    print(
        label,
        level,
        len(results),
        "failed",
        len(failures),
        report["seconds"],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--level", type=int, default=0)
    cli.add_argument("--steps", type=int, default=4)
    cli.add_argument("--extra", action="store_true")
    audit(**vars(cli.parse_args()))
