"""Cross-section experiment on the two outer eye regions, with an editable output."""

from time import monotonic
from types import SimpleNamespace
import argparse
import numpy as np
from cache100 import valid, verify
from archive101 import CACHE
from target import read, write, digest, SUBJECT
from installed import prepare
from inspect_master import open_file, bpy
from relief_nodes import attach
from registered import recorded, observed
from skin_tracks import measure
from harness.crease_banks import equations, combine, lookup, project, groove
from harness.material_relief import SIZE

TARGET = tuple(v * 2 for v in SIZE)


def attribute(obj, key, n):
    t = obj.data.attributes[key]
    out = np.empty(len(t.data) * n, "f")
    t.data.foreach_get("vector" if n == 3 else "value", out)
    return out.reshape(-1, n) if n == 3 else out


def points(x, key):
    ids = x.ids
    raw = [
        attribute(x.body, key + attr, n)
        for attr, n in [(" coordinates", 3), (" gain", 1)]
    ]
    obj = x.body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    v = [
        attribute(obj, key + attr, n)[ids]
        for attr, n in [(" coordinates", 3), (" gain", 1)]
    ]
    uv = np.zeros_like(x.neutral, dtype="f")
    gain = np.zeros(len(uv), "f")
    uv[x.skin], gain[x.skin] = v
    return raw, uv, gain


def enrich(x, p, frames, stage, pixels):
    raw, uv, gain = points(x, "Measured folds smile")
    rows = []
    samples = []
    history = {}
    for angle, row, cam in frames:
        if row.get("rejected"):
            history[angle] = dict(rejected=True)
            continue
        if (
            verify(row["ref"])["sha"] != row["parent"]
            or verify(row["key"])["sha"] != row["sha"]
        ):
            raise ValueError("Check measurement cache")
        history[angle] = dict(source=row["sha"], neutral=row["parent"], regions={})
        for area in ["right_eye", "left_eye"]:
            try:
                patch = measure(row, cam, area, pixels, x, p)
            except ValueError as exc:
                if str(exc) != "Truncated observation":
                    raise
                history[angle]["regions"][area] = dict(rejected=True)
                continue
            stats = patch.report["turn"]["stats"]
            meta = dict(
                used=False, supported=stats["supported"], usable=stats["usable"]
            )
            history[angle]["regions"][area] = meta
            if (
                stats["supported"] < 24
                or stats["usable"] < 18
                or stats["coverage"] < 0.83
            ):
                continue
            eq = equations(
                patch,
                cam,
                p,
                uv,
                gain,
                TARGET,
                anchors=stage in {"holds", "restrained"},
            )
            if eq is None:
                continue
            rows.append(eq)
            meta.update(used=True, constraints=len(eq[1]))
            if stage != "angles":
                prior = groove(
                    patch,
                    "R" if area == "right_eye" else "L",
                    supported=stage in {"evidence", "holds", "restrained"},
                )
                off, screen = lookup(patch, cam, p + x.seam, uv, gain, TARGET)
                h, g = project(screen, patch.frame, prior)
                samples.append((area, angle, off, h, g))
    field, report = combine(rows, samples, TARGET, stage)
    print(report, history, flush=True)
    table = {"rest": (np.zeros_like(field), *raw), "smile": (field, *raw)}
    return table, dict(
        stage=stage,
        pixels=pixels,
        geometry=x.level,
        cameras=history,
        linearization=report,
    )


def save(body, folder, file, table, control):
    folder.mkdir(exist_ok=False)
    attach(body, folder, table, {"smile": control}, label="Fold cross sections")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)


def hero(master, label, stage, views=None, level=4, pixels=376):
    from resolution import Evaluator

    tic = monotonic()
    cfg, src, out = prepare(master, label, "measured_crease")
    x = Evaluator(master)
    x.select(level)
    x.close()
    x.level = level
    x.r = np.array([1, 2, 3, 4, 5, 7, 8], dtype=np.uint8)[x.part]
    x.ids = x.mapping["Master"][0]
    x.skin = np.arange(len(x.ids))
    if x.states["smile"].get("Detail Smile") != 1.0:
        raise ValueError("Unbound pose")
    posed, _ = x.frame(x.states["smile"])
    _, _, cams = recorded("angles")
    data = observed("angles", "smile", views or ["front", "right45"])
    frames = [(key, row, cams[key]) for key, row in data.items()]
    table, report = enrich(x, posed, frames, stage, pixels)
    body, rig = open_file(src)
    file = out / SUBJECT.blend
    save(body, out, file, table, "Detail Smile")
    stats = dict(parent=master, seconds=round(monotonic() - tic, 2), **report)
    write(out / "master.json", dict(cfg, sha256=digest(file), measured_crease=stats))
    write(out / "recipes.json", dict(read(src / "recipes.json"), master=label))
    print(label, stats["seconds"], flush=True)


def development(study, master, label, stage, level, pixels, views):
    from fixtures import reopen, command, pose, camera, DEV

    if views:
        raise ValueError("Fixture fit is always from the front")
    tic = monotonic()
    folder = CACHE / valid(study)
    cfg = read(folder / (valid(master) + ".json"))
    if cfg["actor"] not in DEV:
        raise ValueError("Use a development fixture")
    file = folder / (valid(label) + ".blend")
    if file.exists() or file.with_suffix(".json").exists():
        raise FileExistsError(label)
    body, keys, v, t, r = reopen(folder, master, cfg, level)
    ix, tri = np.unique(t, return_inverse=True)
    p = pose(keys, command(cfg, "smile", master))[ix]
    num = len(body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices)
    skin = ix < num
    x = SimpleNamespace(
        body=body,
        ids=ix[skin],
        skin=skin,
        level=level,
        neutral=v[ix],
        tri=tri.reshape(-1, 3),
        seam=np.zeros(3),
        r=np.array([1, 2, 3, 4, 5, 7, 8], dtype="u1")[r],
    )
    front = cfg["records"]["front"]
    table, report = enrich(
        x, p, [("front", front["series"]["smile"], camera(front))], stage, pixels
    )
    body, *_ = reopen(folder, master, cfg, level)
    save(body, folder / label, file, table, cfg["controls"]["smile"])
    cfg[label] = digest(file)
    cfg["measured_crease"] = dict(
        parent=master, seconds=round(monotonic() - tic, 2), **report
    )
    write(file.with_suffix(".json"), cfg)
    print(label, cfg["measured_crease"]["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument(
        "--stage",
        choices=["angles", "prior", "combined", "evidence", "holds", "restrained"],
        default="combined",
    )
    cli.add_argument("--study")
    cli.add_argument("--views", nargs="+")
    cli.add_argument("--level", type=int, choices=[2, 3, 4], default=4)
    cli.add_argument("--pixels", type=int, default=376)
    opt = vars(cli.parse_args())
    study = opt.pop("study")
    if study:
        development(study, **opt)
    else:
        hero(**opt)
