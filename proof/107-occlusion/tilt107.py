"""Orbit one dental projection as a diagnostic and challenge with known optics."""

from time import monotonic
import argparse
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
from data107 import valid, read, write, digest, source, OUT
from evidence107 import evidence
from inspection.enamel_evidence import minimum, field, shift
from harness.visible_arch import center


def trial(frame, v, t, lab, angles, scales, obs, radius=62):
    pivot = center(v, t, lab)
    view = frame.lens
    bearing = np.degrees(np.arctan2(view.R[2, 0], view.R[2, 2]))
    values = []
    for d in angles:
        # Keep the front pair's common pivot at the same camera depth.
        # Independently optimise 2D translation, even if the implied motion
        # of nearby skull landmarks would be unacceptable.
        R = (
            view.R
            @ Rotation.from_euler("y", -np.sign(bearing) * d, degrees=True).as_matrix()
        )
        for scale in scales:
            target = replace(
                view,
                R=R,
                origin=pivot - R.T @ view.R @ (pivot - view.origin),
                focal=view.focal * scale,
            )
            clipped = replace(frame, lens=target)
            # Scale around the pivot in the pixel grid, correcting for the
            # principal point which may be well outside this crop.
            pivot_delta = (
                frame.project(pivot[None])[0, :2] - clipped.project(pivot[None])[0, :2]
            )
            target = replace(
                target, center=target.center + frame.affine[:, :2] @ pivot_delta
            )
            ck = replace(frame, lens=target)
            if (
                np.linalg.norm(ck.project(pivot[None]) - frame.project(pivot[None]))
                > 1.0e-6
            ):
                raise ValueError("Check pivot")
            q = ck.labels(v, t, lab)
            grid = field(obs, q, radius)
            dx, dy = minimum(grid)
            pred = shift(q, dx, dy)
            r = obs.compare(pred)
            if abs(grid.min() - obs.loss(pred)) > 1.0e-7:
                raise ValueError("Check crop")
            values.append(
                dict(
                    tilt=float(d),
                    scale=float(scale),
                    yaw=float(np.degrees(np.arctan2(R[2, 0], R[2, 2]))),
                    loss=float(grid.min()),
                    agreement=1 - r["wrong"] / r["labelled"],
                    dxy=[dx, dy],
                    edge=bool(max(abs(dx), abs(dy)) == radius),
                )
            )
    return values


def run(
    tag,
    fit_name="real1",
    prior="rimclean1",
    lens="cam_inspect1c7",
    mode="photo",
    interval=3.0,
    step=0.08,
):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    folder = OUT / valid(fit_name)
    doc = read(folder / "fits.json")
    f = source(doc["source"])
    if f.meta["seal"] != doc["inputs"] or digest(folder / "fits.npz") != doc["file"]:
        raise ValueError("Check prior and solution")
    base, t, lab = f.arch(prior)
    if mode == "known":
        variants = [("truth", f.arch("contour3")[0])]
    else:
        with np.load(folder / "fits.npz") as file:
            variants = [
                (k, file["_".join((prior, lens, k))]) for k in ["rigid", "arch"]
            ]
    data = {}
    for k in ("left", "right"):
        obs = evidence(f.images[k], mode)
        frame = f.project(lens, k)
        for name, x in variants:
            rec = trial(
                frame,
                x,
                t,
                lab,
                np.arange(-12, 10) * interval,
                np.arange(-2, 6) * step + 1.0,
                obs,
            )
            idxs = {
                "pivot": [r for r in rec if r["tilt"] == 0 and r["scale"] == 1.0],
                "scale": [r for r in rec if r["tilt"] == 0],
                "tilt": [r for r in rec if r["scale"] == 1.0],
                "both": rec,
            }
            best = {s: min(g, key=lambda r: r["loss"]) for s, g in idxs.items()}
            for s, r in best.items():
                print(
                    k,
                    name,
                    s,
                    round(r["loss"], 3),
                    round(r["agreement"], 3),
                    round(r["yaw"], 1),
                    round(r["scale"], 2),
                    r["dxy"],
                    round(monotonic() - tick, 2),
                    flush=True,
                )
            data[k + "_" + name] = dict(grid=rec, best=best)
    write(
        out / "tilt.json",
        dict(
            source=fit_name,
            inputs=digest(folder / "fits.json"),
            prior=prior,
            lens=lens,
            mode=mode,
            results=data,
            seconds=round(monotonic() - tick, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--fit-name", default="real1")
    cli.add_argument("--prior", default="rimclean1")
    cli.add_argument("--lens", default="cam_inspect1c7")
    cli.add_argument("--mode", choices=("photo", "known"), default="photo")
    run(**vars(cli.parse_args()))
