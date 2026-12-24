"""Independently register ear position before high-frequency integration."""

import time
import shutil
import argparse
from PIL import Image
import numpy as np
from target import HOME, write, digest
from harness.profile_anchor import elastic_shift, register
from harness.contact import crossings
from harness.surface import ratio
from harness.orbit import rotate
from details import window
from likeness import reload
from conform import EAR_ROOT, EAR_RIM, mirror
from studio import save, board
from base import triangles, normals, catmull
from raster import interp
from multires import limit


def image(v, q, cam):
    s, c = cam.fitted()
    f = triangles(q)
    hit, t, z = s.view.raster(v + c, f, s.cam)
    field = interp(normals(v, q), f, hit, t) @ rotate(s.cam[None])[0].T
    field[hit < 0] = 0
    return field.astype("f")


def ids(key):
    pts = np.array(EAR_ROOT + EAR_RIM)
    return pts if key == "left" else mirror()[pts]


def site(v, key):
    return v[ids(key)].mean(0) + [0.0, 0.0, 0.009]


def proposal(v, q, cam, key):
    s, c = cam.fitted()
    op, quad = catmull(len(v), q)
    n = image(op @ v, quad, cam)
    p = site(v, key)
    x = cam.raw(np.array([p, p + [0, 0.001, 0], p + [0, 0, 0.001]]))[:, :2]
    off, scale, score = register(n, s.fields["normal"], x[0], s.view.pitch)
    jac = (x[1:] - x[0]).T
    if np.linalg.cond(jac) > 2.0:
        raise ValueError("Both profiles required")
    mm = np.linalg.solve(jac, off)
    return dict(
        corr=round(float(score), 5),
        scale=scale,
        mm=mm.round(4).tolist(),
        anchor=p.tolist(),
    )


def update(v, q, results, strength):
    out = v.copy()
    for data in results.values():
        shift = np.r_[0.0, np.asarray(data["mm"]) * 0.001]
        out = elastic_shift(
            out, np.array(data["anchor"]), shift, data["scale"], strength
        )
    f = triangles(q)
    area = ratio(v, out, f)
    info = dict(
        min_area=round(float(area.min()), 4),
        max_shift=round(1000 * float(np.linalg.norm(out - v, axis=1).max()), 4),
        contacts=[len(crossings(x, f)) for x in (out, limit(out, q))],
    )
    return out, info


def review(out, variants, frames, *, title="Profile normals"):
    rows = []

    def vis(n):
        return Image.fromarray(np.uint8(np.clip((n + 1) * 127.5, 0, 255)))

    report = {}
    for key in ("left", "right"):
        cam = frames[key]
        s, c = cam.fitted()
        v, q = variants[0]
        x, y = np.rint(cam.raw(np.array([site(v, key)]))[0, :2]).astype(int)
        pitch = s.view.pitch
        width = int(round(0.053 / pitch))
        height = int(round(0.049 / pitch))
        images = [Image.fromarray(window(key)["rgb"]), vis(s.fields["normal"])]
        metrics = []
        for a, b in variants:
            pred = image(a, b, cam)
            images.append(vis(pred))
            uv = cam.raw(np.array([site(v, key)]))[0, :2]
            off, scale, score = register(pred, s.fields["normal"], uv, pitch)
            dx, dy = np.meshgrid(
                np.arange(pred.shape[1]) - x, np.arange(pred.shape[0]) - y
            )
            local = (dx * dx + dy * dy) * pitch**2 < 0.041**2
            degrees = np.rad2deg(
                np.arccos(np.clip((s.fields["normal"] * pred).sum(-1), -1, 1))
            )
            metrics.append(
                dict(
                    mean=round(float(degrees[local].mean()), 2),
                    corr=round(float(score), 3),
                    scale=scale,
                    gap_mm=round(float(np.linalg.norm(off) * pitch * 1000), 2),
                )
            )
        report[key] = metrics
        rows.append(
            [
                a.crop((x - width, y - height, x + width, y + height)).resize(
                    (289, 268), Image.Resampling.LANCZOS
                )
                for a in images
            ]
        )
    save(board(rows, title=title), out / "ears.jpg")
    return report


def run(source, label, strength=0.92, compare=None, paired=False):
    if source == label or label in ("lenses", "cap", "aligned", "protected"):
        raise ValueError("Use a new label")
    t = time.monotonic()
    dest = HOME / label
    dest.mkdir(exist_ok=True, parents=True)
    file = HOME / source / "initial.npz"
    data = dict(np.load(file))
    v, q = data["v"], data["q"]
    frames = reload(v, file.parent)
    probes = {k: proposal(v, q, frames[k], k) for k in ["left", "right"]}
    print(probes, flush=True)
    if compare:
        variants = []
        for m in compare:
            r = np.load(HOME / m / "level2.npz")
            variants.append((limit(r["v"], r["q"]), r["q"]))
        rep = review(
            dest,
            variants,
            frames,
            title="Profile normals    /    " + "    ·    ".join(compare),
        )
        print(rep)
        write(dest / "review.json", dict(labels=compare, summary=rep))
        return
    from harness.profile_anchor import consensus

    fitted = consensus(probes) if paired else probes
    proposal_strength = strength
    for _ in range(7):
        a, check = update(v, q, fitted, proposal_strength)
        if check["min_area"] > 0.32 and not any(check["contacts"]):
            break
        proposal_strength *= 0.78
    else:
        raise ValueError("Unstable profile correction")
    op, quad = catmull(len(v), q)
    rep = review(
        dest,
        [(op @ v, quad), (op @ a, quad)],
        frames,
        title="Portrait    /    Predicted normal    /    Template    /    Registered",
    )
    print(check, rep, flush=True)
    data["v"] = a
    np.savez(dest / "initial.npz", **data)
    shutil.copyfile(file.parent / "lenses.json", dest / "lenses.json")
    write(
        dest / "ears.json",
        dict(
            probes=probes,
            fitted=fitted,
            paired=paired,
            metrics=rep,
            strength=proposal_strength,
            requested=strength,
            contact=check,
            source=digest(file),
            seconds=round(time.monotonic() - t, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="aligned")
    cli.add_argument("--label", required=True)
    cli.add_argument("--strength", type=float, default=0.92)
    cli.add_argument("--compare", nargs="+")
    cli.add_argument("--paired", action="store_true")
    run(**vars(cli.parse_args()))
