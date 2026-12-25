"""Reopen the full head and measure the same oral materials across expressions."""

from time import monotonic
import argparse
import numpy as np
from PIL import Image
from data107 import valid, write, read, digest, source, OUT
from pose_seed import plates
from face_angles import observed
from harness.stage import invert
from mouth import material_rows, label_mesh, GROUPS
from inspection.crown_address import crown_ids
from inspection.projection import directions, unit, Screen
from inspection.visibility import distance
from depth_inputs import draw, interp, REF
from evidence107 import evidence, patch
from checkwrap107 import labels
from show107 import score
from registered import performance
from smile104 import panel
from plates import clay

ACTIONS = ["smile", "aa", "ee", "bite", "labial"]


def affine(plane, warp, tests, action):
    if action == "smile":
        action = "neutral"
    if (
        not tests["neutral"]["reliable"]
        or action not in tests
        or not tests[action]["reliable"]
    ):
        return
    ref = np.vstack([invert(np.array(tests["neutral"]["matrix"])), [0.0, 0.0, 1.0]])
    shift = (
        np.eye(3)
        if action == "neutral"
        else np.vstack([np.asarray(tests[action]["matrix"]), [0.0, 0.0, 1.0]])
    )
    ratio = plane.step / plane.pitch
    a = np.eye(3)
    a[:2, :2] *= ratio
    a[:2, 2] = plane.center - 0.5 * (np.asarray(plane.size) - 1) * ratio
    return (ref @ shift @ np.vstack([invert(np.array(warp)), [0.0, 0.0, 1.0]]) @ a)[:2]


def capture(tag, source_name="fields1"):
    out = OUT / valid(tag)
    out.mkdir()
    t0 = monotonic()
    f = source(source_name)
    doc = read(REF)
    entries = {}
    for act in ACTIONS:
        frame = observed(doc["records"], act)
        for s, g, pin in plates(act, doc["records"]):
            k = s.bearing
            if s.split != "fit" or s.plane.step != 0.16:
                raise ValueError("Check evidence")
            if k not in f.order:
                continue
            a = affine(s.plane, frame[k]["warp"], doc["pairs"][k]["tests"], act)
            if a is None:
                continue
            row = {
                name + "_" + token: getattr(values, token)
                for name, values in g.items()
                for token in ["likely", "core", "possible"]
            }
            row.update(rgb=s.rgb, affine=a)
            if act == "smile":
                if any(
                    not np.array_equal(v, f.images[k][key])
                    for key, v in row.items()
                    if key in f.images[k]
                ):
                    raise ValueError("Existing smile evidence changed")
            key = act + "_" + k
            file = out / (key + ".npz")
            np.savez_compressed(file, **row)
            entries[key] = dict(
                image=s.source, reading=pin, grid=digest(file), bearing=k, action=act
            )
        print(act, len(entries), round(monotonic() - t0, 2), flush=True)
    write(
        out / "other.json",
        dict(
            source=source_name,
            inputs=f.meta["seal"],
            alignment=digest(REF),
            entries=entries,
            seconds=round(monotonic() - t0, 2),
        ),
    )


def grids(tag="other1"):
    folder = OUT / valid(tag)
    d = read(folder / "other.json")
    f = source(d["source"])
    if d["inputs"] != f.meta["seal"] or d["alignment"] != digest(REF):
        raise ValueError("Evidence changed")
    db = {a: {} for a in ACTIONS}
    for k, row in d["entries"].items():
        file = folder / (valid(k) + ".npz")
        if digest(file) != row["grid"]:
            raise ValueError("Grid changed")
        with np.load(file) as h:
            db[row["action"]][row["bearing"]] = dict(h)
    return f, db


def projected(c, z, r, n):
    t, v = r.tri, r.action
    h, b, d = draw(v, t, c, z["affine"], z["rgb"].shape[:2][::-1])
    norm = unit(interp(n, t, h, b) @ c.R.T).astype("f")
    ids = np.where(h >= 0, r.part[h], 0)
    d[h < 0] = -1.0e4
    norm[h < 0] = 0
    return Screen(h, b, d.astype("f"), norm, ids)


def view(f, shots, act, master, pose, band, lens, light):
    lab = crown_ids(pose)
    n = directions(pose.action, pose.tri)
    pieces = {}
    scores = {}
    for k, z in shots.items():
        s = projected(f.lenses[lens][k], z, pose, n)
        tile = clay(s, 0.16, light=light if k == "left" else -light)
        hit = np.where(s.part == 5, lab[s.hit], 0)
        record, col = labels(s, z, k, band, vars(pose))
        region = label_mesh(s, pose.tri, band)
        for key, types in GROUPS.items():
            raw = z[key + "_likely"]
            est = np.isin(region, types)
            if raw.any() and est.any():
                record[key]["edges"] = list(map(float, distance(raw, est, 0.16)))
        y, x = np.nonzero(z["whole_likely"])
        center = np.array([np.median(x), np.median(y)])
        if act == "smile":
            ev = evidence(f.images[k])
            center = np.array([np.median(q) for q in np.where(ev.positive)[::-1]])
            record["identity"] = ev.compare(hit)
            desc = f"Crown match   {score(ev,hit):.1f}%"
        else:
            desc = "Opening   %.1f%%     Enamel   %.1f%%" % (
                100 * (record["opening"]["dice"] or 0),
                100 * (record["enamel"]["dice"] or 0),
            )
        extent = (190, 120)
        cut = lambda x: patch(x, center, extent)
        areas = "Lip band    %.1f%%     Visible teeth    %.0f mm²" % (
            100 * (record["lip_band"]["dice"] or 0),
            0.16**2 * record["enamel"]["pred"],
        )
        pieces[k] = [
            (cut(Image.fromarray(z["rgb"])), k),
            (cut(tile), desc),
            (cut(col), areas),
        ]
        scores[k] = record
    return scores, pieces


def compare(
    tag,
    masters,
    photo="other1",
    lens="cam_inspect1c7",
    light=38,
    actions=ACTIONS,
    level=2,
):
    if len(set(masters)) != len(masters) or not set(actions) <= set(ACTIONS):
        raise ValueError("Check comparisons")
    out = OUT / valid(tag)
    out.mkdir()
    t0 = monotonic()
    f, db = grids(photo)
    pics = {act: [] for act in actions}
    results = {}
    for master in masters:
        records = {}
        band = None
        for act, pose in performance(valid(master), actions, level):
            if band is None:
                band = material_rows(pose)
            result, crops = view(f, db[act], act, master, pose, band, lens, light)
            records[act] = result
            pics[act].append(crops)
            print(
                master,
                act,
                [
                    (k, round(np.mean([v[k]["dice"] or 0 for v in result.values()]), 3))
                    for k in ("lip_band", "opening", "enamel")
                ],
                round(monotonic() - t0, 2),
                flush=True,
            )
        results[master] = dict(sha=pose.sha, regions=records)
    captions = ["Reference", *masters]
    for act, images in pics.items():
        order = [
            k for k in ("front", "left", "right", "right45", "low") if k in db[act]
        ]
        for layer, key in enumerate(["clay", "visible"], 1):
            rows = [
                [images[0][k][0]] + [column[k][layer] for column in images]
                for k in order
            ]
            panel(captions, (380, 240), rows).save(
                out / (act + "_" + key + ".jpg"), quality=96, subsampling=0
            )
    write(
        out / "results.json",
        dict(
            photo=photo,
            inputs=digest(OUT / photo / "other.json"),
            lens=lens,
            level=level,
            light=light,
            results=results,
            seconds=round(monotonic() - t0, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("masters", nargs="*")
    cli.add_argument("--photo", default="other1")
    cli.add_argument("--lens", default="cam_inspect1c7")
    cli.add_argument("--actions", nargs="+", default=ACTIONS)
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--light", type=int, default=38)
    p = vars(cli.parse_args())
    if not p["masters"]:
        capture(p["tag"])
    else:
        compare(**p)
