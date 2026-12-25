"""Reopen the contributing masters. Keep one frame for the face through the chain."""

import argparse
from time import monotonic
import numpy as np
from drive115 import (
    OUT,
    valid,
    write,
    read,
    digest,
    HOME,
    SUBJECT,
    project,
    performance,
    material_rows,
    STEP,
    BANDS,
    REF,
    sources,
    neutral,
    measurements,
)
from screens108 import load
from inspection.visibility import dice
from mouth import GROUPS


def ancestry(last, first):
    d = read(HOME / valid(last) / "master.json")
    db = {
        p.parent.name: read(p)
        for p in HOME.glob("*/master.json")
        if (p.parent / "recipes.json").exists()
    }
    hashes = {z["sha256"]: k for k, z in db.items() if z.get("sha256")}
    rows = []
    for step, record in d.items():
        if isinstance(record, dict) and isinstance(record.get("parent"), str):
            key = record["parent"]
            tag = hashes.get(key, key)
            if tag not in db:
                continue
            base = db[tag]
            if record.get("prior", base["sha256"]) != base["sha256"] or any(
                d.get(k) != v for k, v in base.items() if k != "sha256"
            ):
                raise ValueError(("Wrong ancestry", tag))
            rows.append((len(base), tag, step))
    order = sorted(rows) + [(len(d), last, None)]
    start = [i for i, (_, a, s) in enumerate(order) if a == first]
    if len(start) != 1:
        raise ValueError("Check first step")
    chain = order[start[0] :]
    for (_, a, step), (_, b, _) in zip(chain, chain[1:]):
        if set(db[b]) - set(db[a]) != {step}:
            raise ValueError(("Incomplete chain", a, b))
    return [(v, step) for _, v, step in chain]


def run(
    tag,
    first="action6",
    master="refined1",
    study="cleft4",
    level=2,
    actions=("aa", "smile", "bite"),
    resume=False,
):
    out = OUT / valid(tag)
    out.mkdir(exist_ok=resume)
    d, f, db, views = load(study)
    lens = d["lens"]
    links = read(REF)
    inputs = {}
    for s in sources(actions, links["records"]):
        if not s.profile or s.bearing not in db[s.action]:
            continue
        z = db[s.action][s.bearing]
        if not np.array_equal(s.rgb, z["rgb"]) or s.plane.step != STEP:
            raise ValueError("Wrong screen registration")
        test = links["pairs"][s.bearing]["tests"]["neutral"]
        photo = neutral(z, test)
        inputs[s.action, s.bearing] = (s, photo)
    chain = ancestry(master, first)
    config = dict(
        chain=chain,
        study=study,
        lens=lens,
        level=level,
        actions=list(actions),
        inputs=digest(REF),
    )
    file = out / "config.json"
    if resume:
        import json

        if read(file) != json.loads(json.dumps(config)):
            raise ValueError("Different plan")
    else:
        write(file, config)
    rows = []
    start = monotonic()
    stage = "seed"
    for name, next_stage in chain:
        stamp = monotonic()
        results = {}
        saved = {}
        folder = HOME / valid(name)
        rec = read(folder / "recipes.json")
        sha = digest(folder / SUBJECT.blend)
        key = out / (name + ".npz")
        audit = out / (name + ".json")
        if resume and audit.exists():
            if (
                read(audit)["sha"] != sha
                or read(audit)["recipe"] != digest(folder / "recipes.json")
                or digest(key) != read(audit)["file"]
            ):
                raise ValueError("Cannot resume stale reading")
            rows.append(name)
            stage = next_stage
            continue
        band = None
        for act, pose in performance(
            name, [a for a in actions if a in rec["actions"]], level
        ):
            if band is None:
                band = material_rows(pose)
            for k, z in db[act].items():
                profile = (act, k) in inputs
                A = project(f.lenses[lens][k], z, pose, band, states=profile)
                if (
                    name == master
                    and level == d["level"]
                    and not all(
                        np.array_equal(q, views[master][act, k][j])
                        for j, q in A.items()
                    )
                ):
                    raise ValueError("Different final reading")
                stats = {
                    g: float(dice(z[g + "_likely"], np.isin(A["labels"], codes)))
                    for g, codes in GROUPS.items()
                }
                record = dict(overlap=stats)
                code = valid(act + "_" + k)
                saved[code + "_label"] = A["labels"]
                if profile:
                    src, photo = inputs[act, k]
                    traces, y = measurements(src, photo, z, A)
                    saved[code + "_rows"] = traces
                    saved[code + "_y"] = y
                    record["bands"] = {}
                    for part, (lo, hi) in BANDS.items():
                        use = (y >= lo) & (y < hi) & np.isfinite(traces).all(axis=0)
                        a, b, c, e = traces[:, use] * STEP
                        if len(a) < 0.92 * (hi - lo) / STEP:
                            raise ValueError("Unseen profile")

                        def rms(x):
                            return float(np.mean(x**2) ** 0.5)

                        record["bands"][part] = dict(
                            n=len(a),
                            posed=rms(e - b),
                            rest=rms(c - a),
                            motion=rms((e - c) - (b - a)),
                            bias=float((e - b).mean()),
                        )
                results[code] = record
        np.savez_compressed(key, **saved)
        row = dict(
            sha=sha,
            stage=stage,
            file=digest(key),
            recipe=digest(folder / "recipes.json"),
            results=results,
            seconds=round(monotonic() - stamp, 2),
        )
        write(audit, row)
        print(
            name,
            stage,
            np.round(
                [
                    v["bands"]["middle"]["posed"]
                    for k, v in results.items()
                    if "bands" in v
                ],
                2,
            ),
            round(monotonic() - start, 2),
            flush=True,
        )
        rows.append(name)
        stage = next_stage
    seconds = sum(read(out / (n + ".json"))["seconds"] for n in rows)
    write(
        out / "index.json",
        dict(
            order=rows,
            files={n: digest(out / (n + ".json")) for n in rows},
            config=digest(file),
            seconds=round(seconds, 2),
        ),
    )
    print(tag, len(rows), round(seconds, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="refined1")
    cli.add_argument("--first", default="action6")
    cli.add_argument("--study", default="cleft4")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--resume", action="store_true")
    run(**vars(cli.parse_args()))
