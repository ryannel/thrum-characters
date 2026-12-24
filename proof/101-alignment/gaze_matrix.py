"""Cross eye-bone rotation, undamped look controls, lid closure and speech."""

from time import monotonic
import argparse
import numpy as np
from scipy.spatial.transform import Rotation
from cache100 import valid
from target import HOME, SUBJECT, read, write, digest
from inspection.contacts import Contacts, classify, by_type
from glance100 import apertures
from rig_shapes import rotation
from archive101 import CACHE

AIMS = ((0, 0), (-15, 0), (15, 0), (0, 12), (0, -12), (-11, 9), (11, -9))
EXTREME = (
    (-22, 0),
    (22, 0),
    (0, 18),
    (0, -18),
    (-16, 14),
    (16, -14),
    (-16, -14),
    (16, 14),
)
LEVELS = (0.0, 0.36, 0.63, 0.79, 0.875, 0.91, 0.9330127, 0.955, 0.98, 1.0)


def aim(rig, weights):
    result = []
    for side, sign in [("Right", -1), ("Left", 1)]:

        def key(k):
            return weights.get("eyeLook" + k + side, 0.0)

        x = 22.0 * sign * (key("Out") - key("In"))
        y = 18.0 * (key("Down") - key("Up"))
        rotation(rig, "Eye" + side, [y, x, 0.0])
        result.append(Rotation.from_rotvec(np.deg2rad([y, x, 0.0])).as_matrix())
    return result


def state(preset, yaw, pitch, u):
    row = preset.copy()
    for side, sign in [("Right", -1), ("Left", 1)]:
        if yaw:
            row["eyeLook" + ("Out" if yaw * sign > 0 else "In") + side] = (
                abs(yaw) / 22.0
            )
        if pitch:
            row["eyeLook" + ("Up" if pitch > 0 else "Down") + side] = abs(pitch) / 18.0
        row["eyeBlink" + side] = u + (1.0 - u) * row.get("eyeBlink" + side, 0.0)
    return row


def pivots(v, t, r):
    ids = np.unique(t[(r >= 1) & (r <= 3)])
    mid = v[ids, 0].mean()
    return [ids[v[ids, 0] < mid], ids[v[ids, 0] > mid]]


def centers(rig):
    from master import AXES

    return [
        np.asarray(rig.data.bones["Eye" + side].head_local) @ AXES * 1000.0
        for side in ("Right", "Left")
    ]


def residual(eyes, rest, posed, rotations, origins):
    from inspection.dynamics import rigid_error

    return max(
        rigid_error(rest[ix], posed[ix], c, R)
        for ix, R, c in zip(eyes, rotations, origins, strict=True)
    )


def run(master, label, level=0, actions=None, fine=False, extreme=False):
    tick = monotonic()
    path = HOME / valid(master)
    rec = read(path / "recipes.json")["actions"]
    out = CACHE / valid(label)
    from resolution import Evaluator

    scene = Evaluator(master)
    scene.select(level)
    rig = scene.rig
    v, t, r = scene.neutral + scene.center, scene.tri, scene.part
    center = v[np.unique(t[r == 2])].mean(0)
    where = np.all(
        abs(v[t].mean(axis=1) - center) < np.array([63.0, 28.0, 44.0]), axis=1
    )
    # Include complete parent quads so a diagonal change cannot lose an index.
    where = (
        (scene.parent >= 0) & np.isin(scene.parent, np.unique(scene.parent[where]))
    ) | ((r >= 1) & (r <= 3))
    t, r = t[where], r[where]
    ids = np.unique(t)
    t = np.searchsorted(ids, t)
    base = v[ids].astype(float)
    tree = Contacts(base, t)
    eyes = pivots(base, t, r)
    origins = centers(rig)
    results = []
    labels = actions or ["rest"] + [
        k
        for k, s in rec.items()
        if s["controls"].get("Detail " + k.title(), 0.0) == 1.0
    ]
    out.mkdir(exist_ok=False)
    failures = []
    fractions = (
        LEVELS
        if not fine
        else tuple(sorted(set([*LEVELS, *np.linspace(0.84, 1.0, 33)])))
    )
    if extreme and not fine:
        fractions = (0.0, 0.5, 0.9, 0.98, 1.0)
    for k in labels:
        preset = {} if k == "rest" else rec[k]["controls"]
        for yaw, pitch in (EXTREME if extreme else AIMS):
            bad = []
            for u in map(float, fractions):
                ctrl = state(preset, yaw, pitch, u)
                rotations = aim(rig, ctrl)
                pts, tri = scene.frame(ctrl)
                p = pts[ids] + scene.center
                live = np.searchsorted(ids, tri[where])
                if np.any(live >= len(ids)) or not np.array_equal(
                    ids[live], tri[where]
                ):
                    raise ValueError("Check eye patch topology")
                err = residual(eyes, base, p, rotations, origins)
                fixed, _ = classify(r, tree.pairs(p))
                if np.array_equal(live, t):
                    dynamic = fixed
                else:
                    with Contacts(p, live) as current:
                        dynamic, _ = classify(r, current.pairs(p))
                hits = by_type(r, fixed)
                live_hits = by_type(r, dynamic)
                data = apertures(p, t, r, center) if u in (0.0, 1.0) else None
                actual = (
                    apertures(p, live, r, center)
                    if data is not None and not np.array_equal(live, t)
                    else data
                )
                open_at_seal = u == 1.0 and max(x["area"] for x in data + actual) > 0.12
                row = dict(
                    action=k,
                    theta=[yaw, pitch],
                    fraction=float(u),
                    contacts=hits,
                    live_contacts=live_hits,
                    live_aperture=actual,
                    changed=int(np.sum(np.any(live != t, axis=1))),
                    seal_leak=bool(open_at_seal),
                    rigid_mm=err,
                    aperture=data,
                )
                if hits or live_hits:
                    a = np.concatenate([t[fixed], live[dynamic]])
                    contact = p[a].mean((1, 2))
                    row["skin_parents"] = sorted(
                        set(
                            int(i)
                            for i in scene.parent[where][np.r_[fixed, dynamic]].ravel()
                            if i >= 0
                        )
                    )
                    row["extent"] = (
                        np.percentile(contact, [0, 100], axis=0).round(3).tolist()
                    )
                if err > 0.002 or hits or live_hits or open_at_seal:
                    bad.append(row)
                    failures.append(len(results))
                results.append(row)
            if bad:
                first = bad[0]
                print(
                    k,
                    yaw,
                    pitch,
                    len(bad),
                    first["fraction"],
                    first["contacts"],
                    first["live_contacts"],
                    first["seal_leak"],
                    round(first["rigid_mm"], 4),
                    flush=True,
                )
        print(k, len(results), len(failures), round(monotonic() - tick, 2), flush=True)
    tree.close()
    scene.close()
    stats = dict(
        master=master,
        file=digest(path / SUBJECT.blend),
        recipe=digest(path / "recipes.json"),
        level=level,
        extreme=extreme,
        axis_origins=np.asarray(origins).tolist(),
        rows=results,
        failures=failures,
        seconds=round(monotonic() - tick, 2),
    )
    write(out / "gaze.json", stats)
    print(master, level, len(results), len(failures), stats["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--actions", nargs="+")
    cli.add_argument("--level", type=int, default=0)
    cli.add_argument("--fine", action="store_true")
    cli.add_argument("--extreme", action="store_true")
    run(**vars(cli.parse_args()))
