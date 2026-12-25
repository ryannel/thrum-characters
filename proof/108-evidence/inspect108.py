"""Evaluate and inspect proposed displacements on one reopened head."""

import argparse
from dataclasses import replace
from time import monotonic
import numpy as np
from screens108 import OUT, valid, write, digest, ARCH, ACTIONS, grids
from local108 import C7, View
from bounds108 import interval
from bind107 import Stage
from trace107 import load
from registered import performance
from target import HOME
from cache100 import read
from mouth import material_rows, label_mesh
from other107 import projected, panel
from inspection.projection import directions
from inspection.crown_address import crown_ids
from evidence107 import evidence, patch
from show107 import score
from plates import clay
from PIL import Image


def trial(model, tag):
    a, d = load(valid(tag), "bind")
    src = model.model
    if (
        model.doc["inputs"] != a["inputs"]
        or model.doc["report"]["channels"] != a["report"]["channels"]
        or not np.array_equal(d["coeff"], model.F)
        or not np.array_equal(d["dental"], src["dental"])
    ):
        raise ValueError(
            "Reference must share the dental assembly and control vocabulary"
        )
    return d["shape"] - src["shape"]


def run(
    tag,
    studies,
    actions=ACTIONS,
    base="shade1",
    host="occlude5",
    travel="travel8",
    photo="other1",
    lens=C7,
    light=43,
    images=None,
):
    if base in studies or len(set(studies)) != len(studies):
        raise ValueError("Check labels")
    if images is None:
        images = studies
    if not set(images) <= set(studies):
        raise ValueError("Invalid image list")
    out = OUT / valid(tag)
    out.mkdir()
    t0 = monotonic()
    stage = Stage(base, travel)
    if stage.level != 2:
        raise ValueError("Use the detailed surface")
    f, db = grids(photo)
    changes = {k: trial(stage, k) for k in studies}
    signature = read(HOME / valid(host) / "master.json")["paired_arch"]
    if signature["formula"] != digest(ARCH / base / "bind.json"):
        raise ValueError("Check rig revision")
    drift = {}
    results = {}
    band = None
    for a, pose in performance(host, actions, stage.level):
        if band is None:
            ix = np.searchsorted(pose.source_indices, stage.m["ix"])
            if not np.array_equal(pose.source_indices[ix], stage.m["ix"]):
                raise ValueError("Check material indices")
            band = material_rows(pose)
            slots = crown_ids(pose)
        i = stage.names.index("target/" + a)
        actual = pose.action[ix]
        delta = actual - stage.position(i)
        drift[a] = np.quantile(
            np.linalg.norm(delta, axis=1), [0.5, 0.9, 0.99, 1.0]
        ).tolist()
        if np.max(np.linalg.norm(delta[stage.m["teeth"]], axis=1)) > 0.003:
            raise ValueError("Rigid assembly mismatch")
        results[a] = {}
        screens = {}
        panels = {}
        for name in [base, *studies]:
            q = pose.action.copy()
            if name != base:
                q[ix] += stage.op @ np.einsum("i,ijk->jk", stage.F[i], changes[name])
            normals = (
                directions(q, pose.tri) if name == base or name in images else None
            )
            record = {}
            for k, z in db[a].items():
                v = View.build(k, z, f.lenses[lens][k])
                if normals is not None:
                    s = projected(v.frame.lens, z, replace(pose, action=q), normals)
                else:
                    from depth_inputs import draw

                    h, b, d = draw(
                        q, pose.tri, v.frame.lens, z["affine"], v.frame.shape
                    )
                    from inspection.projection import Screen

                    s = Screen(h, b, d, None, np.where(h >= 0, pose.part[h], 0))
                raw = dict(labels=label_mesh(s, pose.tri, band), part=s.part)
                if name == base:
                    screens[k] = raw
                rec = interval(z, screens[k], raw)
                desc = "Opening   %.1f%%" % (100 * rec["regions"]["opening"]["after"])
                if v.sign:
                    e = v.trace(s.part > 0)
                    rec["profile"] = dict(
                        rms=float((e @ e / len(e)) ** 0.5),
                        bias=float(e.mean()),
                        max=float(np.max(abs(e))),
                    )
                    desc = "Profile   %.2f mm" % rec["profile"]["rms"]
                if a == "smile":
                    ev = evidence(f.images[k])
                    hit = np.where(s.part == 5, slots[s.hit], 0)
                    rec["identity"] = ev.compare(hit)
                    percent = score(ev, hit)
                    desc += (
                        f"    ID   {percent:.1f}%"
                        if v.sign
                        else f"Assigned crown   {percent:.1f}%"
                    )
                if normals is not None:
                    y, x = np.nonzero(z["whole_likely"])
                    center = np.array([np.median(x), np.median(y)])
                    if name == base:
                        panels[k] = [
                            (patch(Image.fromarray(z["rgb"]), center, (190, 120)), k)
                        ]
                    im = clay(s, 0.16, light=light if k == "left" else -light)
                    panels[k].append((patch(im, center, (190, 120)), desc))
                record[k] = rec
            results[a][name] = record
        order = [k for k in ("front", "left", "right", "right45", "low") if k in panels]
        panel(
            ["Reference", base, *[k for k in studies if k in images]],
            (380, 240),
            [panels[k] for k in order],
        ).save(out / (a + ".jpg"), quality=96, subsampling=0)
        print(a, round(monotonic() - t0, 2), flush=True)
    inputs = {k: digest(ARCH / k / "bind.json") for k in [base, *studies]}
    write(
        out / "audit.json",
        dict(
            base=base,
            host=host,
            sha=pose.sha,
            travel=travel,
            photo=photo,
            grid=digest(ARCH / photo / "other.json"),
            lens=lens,
            light=light,
            inputs=inputs,
            drift=drift,
            results=results,
            seconds=round(monotonic() - t0, 2),
        ),
    )
    print(tag, round(monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("studies", nargs="+")
    cli.add_argument("--actions", nargs="+", default=ACTIONS)
    cli.add_argument("--images", nargs="+")
    cli.add_argument("--base", default="shade1")
    cli.add_argument("--host", default="occlude5")
    cli.add_argument("--light", type=int, default=43)
    run(**vars(cli.parse_args()))
