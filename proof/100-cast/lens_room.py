"""Inspect the same reopened expression across its registered source views."""

import argparse
import time
import numpy as np
from face_angles import observed, recorded
from response100 import fitted_photo, project
from target import HOME, SUBJECT, write, read, digest
from cache100 import valid, proof
from studio import save, board
from perform import setup, change
from inspect_master import evaluated

PRESETS = {"mouth": (64.0, 1.44), "eye": (40.0, 1.49), "head": (270.0, 0.92)}


def crop(p, cam, angle, part, pitch):
    xy = cam.project(p)
    if part == "mouth":
        center = xy[[474, 493], :2].mean(0) + [cam.R[2, 0] * 14.5 / pitch, 2.0 / pitch]
    elif part == "eye":
        # Centre the outer rim on the side closest to this camera.
        from conform import mirror
        from harness.cranial import LID

        indices = LID if cam.R[2, 0] > 0 else mirror()[LID]
        center = xy[indices[7], :2] + [0.0, 3.5 / pitch]
    elif part == "head":
        head = xy[p[:, 1] >= p[747, 1]]
        center = 0.5 * (head[:, :2].max(0) + head[:, :2].min(0))
    else:
        raise ValueError(part)
    return center


def chart(
    label,
    action,
    subset,
    masters,
    region="mouth",
    level=2,
    thumb=409,
    records="angles",
    reserve=False,
    light=-36,
):
    started = time.monotonic()
    out = HOME / valid(label)
    sources = [HOME / valid(k) for k in masters]
    if out in sources:
        raise ValueError("Check output")
    out.mkdir(exist_ok=True, parents=True)
    spec, data, cams = recorded(records)
    selected = observed(records, action, subset, check=reserve)
    if not selected:
        raise ValueError("No matching views")
    id_hash = {}
    rows = []
    span, aspect = PRESETS[region]
    size = (thumb, round(thumb / aspect))
    optics = {}
    for angle, obs in selected.items():
        lens, pitch = cams[angle], obs["pitch"]
        center = crop(data["limit"], lens, angle, region, pitch)
        optics[angle] = (lens, center, pitch, span, size)
        im = fitted_photo(
            proof(obs["key"]), np.array(obs["warp"]), center, pitch, span, size
        )
        rows.append([im])
    for src in sources:
        rec = read(src / "recipes.json")
        keys, _, _, _, _ = setup(src, level)
        p, t, r = evaluated(1)
        high = p[t, 1].min(1) > 1300
        t, r = t[high], r[high]
        live = change(keys, rec["actions"][action]["controls"])
        xyz = live + [0, float(data["ground"]), 0]
        id_hash[src.name] = digest(src / SUBJECT.blend)
        for row, values in zip(rows, optics.values()):
            row.append(project(xyz, t, r, *values, light=light))
    tag = ("reserved_" if reserve else "") + action + "_" + region
    title = f"{SUBJECT.title}   /   {action.title()}    ·    " + (
        "Check" if reserve else "Fit"
    )
    save(board(rows, ["Reference"] + masters, title), out / (tag + ".jpg"), 2350)
    write(
        out / (tag + ".json"),
        dict(
            controls=action,
            source={k: v["sha"] for k, v in selected.items()},
            order=list(selected),
            models=id_hash,
            level=level,
            assessment=reserve,
            seconds=round(time.monotonic() - started, 3),
        ),
    )
    print(tag, list(selected), round(time.monotonic() - started, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--action", required=True)
    cli.add_argument("--records", default="angles")
    cli.add_argument("--subset", nargs="+")
    cli.add_argument("--masters", nargs="+", required=True)
    cli.add_argument("--region", choices=PRESETS, default="mouth")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--thumb", type=int, default=409)
    cli.add_argument("--light", type=float, default=-36.0)
    cli.add_argument("--reserve", action="store_true")
    chart(**vars(cli.parse_args()))
