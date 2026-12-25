"""Account for the motion of the *visible* profile, including occluder changes."""

import argparse
from time import monotonic
import numpy as np
from bounds108 import neutral, STEP, sources, REF
from screens108 import load, project
from registered import performance, HOME, SUBJECT, Pose
from cache100 import ROOT, valid, write, read, digest
from mouth import material_rows
from inspection.oral_checks import profile_traces
from inspection.control_attribution import blocks, attribute, describe
from harness.silhouette_motion import contour
from perform import change, bpy

OUT = ROOT / ".cache/review115"
GROUPS = dict(
    jaw="jaw",
    mouth=("mouth", "tongue"),
    face=("brow", "eye", "cheek", "nose"),
    detail="Detail ",
)
BANDS = dict(upper=(-13, 2), middle=(2, 17), lower=(17, 32), all=(-13, 32))


def measurements(src, ref, z, A):
    rows = profile_traces(ref, z["rgb"], A["rest"] > 0, A["part"] > 0, src.profile)
    y = (np.arange(len(rows[0])) - src.anchor[1]) * STEP
    return rows, y


def leaders(a, sign):
    mask = a["part"][:, ::sign] > 0
    edge = contour(mask.astype("f") - 0.5)
    x = mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1)
    label = a["labels"][:, ::sign][np.arange(len(x)), x]
    return edge, label


def drive(
    tag,
    master="refined1",
    study="cleft4",
    actions=("smile", "aa", "ee", "bite", "labial"),
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    d, f, db, views = load(study)
    cfg = read(HOME / valid(master) / "master.json")
    if cfg["sha256"] != d["masters"][master]["sha"]:
        raise ValueError("Check rig receipt")
    lens = d["lens"]
    links = read(REF)
    inputs = {}
    for s in sources(actions, links["records"]):
        if not s.profile or s.bearing not in db[s.action]:
            continue
        z = db[s.action][s.bearing]
        if not np.array_equal(s.rgb, z["rgb"]) or s.plane.step != STEP:
            raise ValueError("Source registration changed")
        test = links["pairs"][s.bearing]["tests"]["neutral"]
        photo = neutral(z, test)
        A = views[master][s.action, s.bearing]
        rows, y = measurements(s, photo, z, A)
        inputs.setdefault(s.action, {})[s.bearing] = (s.profile, rows, y)
    result = {}
    band = None
    for act, pose in performance(master, actions, d["level"]):
        if band is None:
            band = material_rows(pose)
            keys = bpy.data.objects["Master"].data.shape_keys.key_blocks
            live = change(keys, {})[pose.source_indices]
            shift = (pose.neutral - live).mean(0)
            if np.max(abs(pose.neutral - live - shift)) > 0.001:
                raise ValueError("Check rest")
        states = blocks(pose.recipe, GROUPS)
        outlines = {k: [] for k in inputs[act]}
        labels = {k: [] for k in inputs[act]}
        errors = {}
        # Evaluate every combination on a live, freshly loaded master.
        # Also remove just the final arch correction family at the same endpoint.
        layers = [keys[k] for k in cfg["paired_arch"]["layers"]]
        for j, row in enumerate(states + [states[-1]]):
            if j == len(states):
                if any(k.mute for k in layers):
                    raise ValueError("Already muted")
                for k in layers:
                    k.mute = True
            try:
                p = change(keys, row)[pose.source_indices] + shift
                if j == len(states) - 1:
                    errors[act] = float(np.max(abs(p - pose.action)))
                    if errors[act] > 0.001:
                        raise ValueError("Changed pose")
                    p = pose.action
                if j == 0:
                    p = pose.neutral
                test = Pose(
                    pose.tag,
                    pose.sha,
                    pose.level,
                    pose.neutral,
                    p,
                    pose.tri,
                    pose.part,
                    row,
                    pose.source_indices,
                )
                for k, (sign, ref, y) in inputs[act].items():
                    render = project(
                        f.lenses[lens][k], db[act][k], test, band, states=False
                    )
                    edge, leader = leaders(render, sign)
                    if j == len(states) - 1:
                        if not np.array_equal(
                            render["labels"], views[master][act, k]["labels"]
                        ):
                            raise ValueError("Missing label identity")
                    outlines[k].append(edge)
                    labels[k].append(leader)
            finally:
                if j == len(states):
                    for key in layers:
                        key.mute = False
                    bpy.context.view_layer.update()
        for k, (sign, ref, y) in inputs[act].items():
            mask = np.asarray(outlines[k])
            lead = np.asarray(labels[k])
            if not np.allclose(mask[[0, -2]], ref[2:], equal_nan=True):
                raise ValueError("Wrong screen registration")
            use = np.isfinite(mask).all(0) & np.isfinite(ref).all(0)
            name = act + "_" + k
            file = out / (valid(name) + ".npz")
            np.savez_compressed(file, y=y, ref=ref, contour=mask, leader=lead, use=use)
            ranks = {}
            for key, (a, b) in BANDS.items():
                target = (y >= a) & (y < b)
                ix = target & use
                if ix.sum() < 0.92 * target.sum():
                    raise ValueError(("Missing rows", act, k, key, int(ix.sum())))
                frames = mask[:-1, ix]
                r = describe(frames, ref[:2, ix], STEP)
                last = (mask[-2, ix] - mask[-1, ix]) * STEP
                r.update(
                    coverage=float(ix.sum() / target.sum()),
                    arch=float(last.mean()),
                    arch_rms=float(np.mean(last**2) ** 0.5),
                    without_arch=float(
                        np.mean(((mask[-1, ix] - ref[1, ix]) * STEP) ** 2) ** 0.5
                    ),
                    materials=np.bincount(lead[-2, ix], minlength=8).tolist(),
                )
                ranks[key] = r
                if key in ("middle", "lower"):
                    print(
                        act,
                        k,
                        key,
                        np.round(
                            [
                                r["observed"],
                                r["motion"],
                                *r["contributions"],
                                r["arch"],
                                r["pose_error"],
                                r["without_arch"],
                            ],
                            2,
                        ),
                        r["materials"],
                        flush=True,
                    )
            result[name] = dict(
                file=digest(file),
                regions=ranks,
                source_error=errors[act],
                orientation=sign,
            )
    secs = round(monotonic() - tick, 2)
    write(
        out / "drive.json",
        dict(
            master=master,
            file=cfg["sha256"],
            study=study,
            lens=lens,
            level=d["level"],
            groups=list(GROUPS),
            seconds=secs,
            results=result,
        ),
    )
    print(tag, secs, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="refined1")
    cli.add_argument("--study", default="cleft4")
    cli.add_argument(
        "--actions", nargs="+", default=("smile", "aa", "ee", "bite", "labial")
    )
    drive(**vars(cli.parse_args()))
