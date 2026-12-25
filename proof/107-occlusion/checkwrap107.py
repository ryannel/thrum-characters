"""Inspect the actual tooth surfaces and lips, with and without pose transport."""

from time import monotonic
import argparse
import numpy as np
from PIL import Image
from data107 import valid, write, read, source, digest, OUT
from trace107 import load, frame
from wrap107 import Wrap
from evidence107 import evidence, patch
from show107 import full, score, overview
from smile104 import panel
from plates import clay
from mouth import material_rows, label_mesh, GROUPS, PALETTE
from registered import performance


def region(f, study, group, host="slip3"):
    p = f.poses[host]
    doc, data = load(study, "jaws")
    if doc["inputs"] != f.meta["seal"] or doc["host"] != host:
        raise ValueError("Check geometry")
    teeth = data["index"]
    lower = np.linalg.norm(p["action"][teeth] - p["neutral"][teeth], axis=1) > 0.05
    x = p["neutral"][teeth[lower]]
    y = p["action"][teeth[lower]]
    U, _, V = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    R = U @ V
    if np.max(abs((x - x.mean(0)) @ R + y.mean(0) - y)) > 0.003:
        raise ValueError("Lower row not rigid")
    v = p["neutral"]
    mid = v[teeth].mean(0)
    active = np.all(abs(v - mid) < np.array([82.0, 73.0, 85.0]), axis=1)
    j = np.flatnonzero(active)
    if not np.all(np.isin(teeth, j)):
        raise ValueError("Check dental crop")
    m = dict(
        teeth=np.searchsorted(j, teeth),
        moving=lower,
        rest=v[j],
        R=np.array([np.eye(3), R]),
        d=np.stack([np.zeros_like(v[j]), p["action"][j] - v[j]]),
    )
    return m, j, data[group] - v[teeth]


def get_fields(f, study, group, config, host="slip3", moving=True):
    m, j, d = region(f, study, group, host)
    wrap = Wrap(m, config["width"], config["damp"], config["sites"])
    v = f.poses[host]["action" if moving else "neutral"].copy()
    v[j] = wrap.bind(int(moving), d, config["mix"])
    return v


def labels(q, rgb, view, band, posed):
    tags = label_mesh(q, posed["tri"], band)
    out = {}
    for part, ids in GROUPS.items():
        mask = np.isin(tags, ids)
        lo = rgb[part + "_core"]
        mid = rgb[part + "_likely"]
        hi = rgb[part + "_possible"]
        n = int((mask & mid).sum())
        den = int(mask.sum() + mid.sum())
        out[part] = dict(
            dice=float(2 * n / den) if den else None,
            n=int(mid.sum()),
            pred=int(mask.sum()),
            absent=int((lo & ~mask).sum()),
            outside=int((mask & ~hi).sum()),
            total=int((lo & ~mask).sum() + (mask & ~hi).sum()),
        )
    return out, Image.fromarray(PALETTE[tags])


def panel_rows(
    f,
    states,
    out,
    band,
    lens="cam_inspect1c7",
    host="slip3",
    directions=("left", "front", "right", "low", "right45"),
    light=43,
):
    p = f.poses[host]
    scores = {}
    pages = []
    masks = []
    for k in directions:
        z = f.images[k]
        a = evidence(z)
        y, x = np.where(a.positive)
        center = np.array([np.median(x), np.median(y)])
        extent = (190, 115)
        photo = patch(Image.fromarray(z["rgb"]), center, extent)
        row = [(photo, k)]
        clr = [(photo, k)]
        rec = {}
        for name, v in states.items():
            f.poses["current"] = dict(p, action=v)
            s, hit = full(f, "current", v[p["points"]], lens, k)
            pic = clay(s, 0.16, light=light if k == "left" else -light)
            r, col = labels(s, z, k, band, p)
            r["tooth"] = a.compare(hit)
            pct = score(a, hit)
            row.append((patch(pic, center, extent), f"Visible match   {pct:.1f}%"))
            clr.append(
                (
                    patch(col, center, extent),
                    "Aperture   %.1f%%     Enamel   %.1f%%"
                    % (r["opening"]["dice"] * 100.0, r["enamel"]["dice"] * 100.0),
                )
            )
            rec[name] = r
            print(
                k,
                name,
                round(pct, 1),
                round(r["opening"]["dice"], 3),
                round(r["enamel"]["dice"], 3),
                flush=True,
            )
        scores[k] = rec
        pages.append(row)
        masks.append(clr)
    del f.poses["current"]
    cols = ["Reference"] + list(states)
    for n, rs in [("geo", pages), ("parts", masks)]:
        panel(cols, (380, 230), rs).save(out / (n + ".jpg"), quality=96, subsampling=0)
        panel(cols, (337, 204), rs[:3]).save(
            out / (n + "_short.jpg"), quality=95, subsampling=0
        )
    order = [1, 4, 0, 2]
    choices = (0, 1, len(cols) - 1)
    panel(
        [cols[i] for i in choices],
        (334, 202),
        [[pages[j][i] for i in choices] for j in order],
    ).save(out / "contrast.jpg", quality=96, subsampling=0)
    return scores


def band_coordinates(f, host):
    _, pose = next(performance(host, ["smile"], 2))
    if (
        pose.sha != f.meta["poses"][host]["master"]
        or np.max(abs(f.poses[host]["action"] - pose.action)) > 0.001
    ):
        raise ValueError("Reopened pose changed")
    return material_rows(pose)


def run(
    tag,
    source_name="fields1",
    study="bite3",
    group="lift14_settled",
    host="slip3",
    lens="cam_inspect1c7",
    light=43,
    config="wrap1",
):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    f = source(source_name)
    band = band_coordinates(f, host)
    np.savez_compressed(out / "band.npz", band=band)
    p = f.poses[host]
    cfg = read(OUT / valid(config) / "wrap.json")
    m, j, d = region(f, study, group, host)
    v = p["action"].copy()
    v[j] = frame(m, 1, d)
    q = get_fields(f, study, group, cfg, host)
    states = {"Earlier fit": p["action"], "Teeth alone": v, "Coupled trial": q}
    scores = panel_rows(f, states, out, band, lens, host, light=light)
    x, t, l = f.arch(host)
    overview([("Earlier fit", x), ("Coupled trial", q[p["points"]])], t, l).save(
        out / "arch.png"
    )
    write(
        out / "visible.json",
        dict(
            source=source_name,
            inputs=f.meta["seal"],
            study=study,
            group=group,
            host=host,
            lens=lens,
            light=light,
            config=config,
            results=scores,
            file=digest(out / "band.npz"),
            seconds=round(monotonic() - start, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--group", default="lift14_settled")
    cli.add_argument("--config", default="wrap1")
    cli.add_argument("--light", type=int, default=43)
    run(**vars(cli.parse_args()))
