"""Independently replay pose and outline fit before the heavier field solve.

Derive draft cameras solely from the pose plates and the outside silhouette.
Never mutate a locked surface. Use the same solver as bind.py.
"""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from cache100 import REVIEW, write, read, digest, folder, valid, verify
from take100 import FIT, VIEWS, PINS, DIM, private, person
from harness.orbit import Camera, TurnFit, extended
from harness.surface import body_quads, unpinch
from bind import evaluate
from base import triangles, catmull
from studio import render
from sheet import board, save


def measurements(key):
    src = verify(key)
    f = folder(key) / "whole" / "pose.npz"
    meta = read(f.with_suffix(".json"))
    if (
        meta["source"] != src["sha"]
        or meta["models"] != digest(PINS)
        or digest(f) != meta["data"]
    ):
        raise ValueError("Check pose receipt")
    with np.load(f) as pose:
        xy = pose["pose"] * np.array([*DIM, 1.0])
    if xy.shape != (63, 3) or not np.isfinite(xy).all():
        raise ValueError(key)
    return dict(pose=xy, mask=person(key, DIM)), dict(
        image=src["sha"],
        pose=meta["data"],
        background=digest(folder(key) / "outline.npz"),
    )


def trace(cv, mask, color):
    segments, _ = cv2.findContours(
        mask.astype("u1"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    cv2.drawContours(cv, segments, -1, color, 2, cv2.LINE_AA)


def outline(ob, v, f, c):
    hit, _, _ = ob.raster(v, f, c)
    visible = hit >= 0
    img = np.full((*visible.shape, 3), (239, 240, 236), "u1")
    img[ob.mask] = (242, 162, 69)
    img[visible] = (25, 66, 79)
    img[visible & ob.mask] = (135, 158, 159)
    trace(img, ob.mask, (205, 87, 36))
    yy, xx = np.where(visible | ob.mask)
    width = min(img.shape[1], max(300, np.ptp(xx) + 30))
    start = max(
        0, min(img.shape[1] - width, round(np.mean([xx.min(), xx.max()]) - width * 0.5))
    )
    return Image.fromarray(img[:, start : start + width])


def draft(path, tag, side=None, strength=1.0):
    config = read(path)
    who = private()
    if who["id"] != config["id"]:
        raise ValueError("Use the study's own cameras")
    h = config["height_m"]
    obs = []
    records = {}
    for view in FIT:
        key = config["frames"][view]
        fields, record = measurements(key)
        records[view] = dict(job=key, **record)
        obs.append(Camera(view, dict(**fields, angle=VIEWS[view]), h))
    space = extended(dict(frame=who["frame"], years=who["years"], height=h))
    fit = TurnFit(space, obs)
    report = dict(record=records, subject=who, recipe=digest(path))
    sections = None
    if side:
        from calipers import measure
        from harness.sagittal import ProfileFit, project_profile

        sections = ProfileFit(space, project_profile(measure(side)[1], h), strength)
        report["lateral"] = dict(job=side, sha=verify(side)["sha"], strength=strength)
    x = None
    rows = []
    labels = []
    for mode, num in (("pose", 16), ("shape", 26)):
        x, _ = fit.solve(mode, initial=x, steps=num, sections=sections)
        v, _ = fit.stance(x).single()
        result = evaluate(fit, x, v)
        report[mode] = dict(x=x.tolist(), metrics=result)
        print(
            mode, {k: (z["iou"], z["mean_mm"]) for k, z in result.items()}, flush=True
        )
        cameras = [o for o in obs if o.name in ("front", "left", "rear", "right")]
        rows.append(
            [outline(ob, v, space.faces, x[fit.chunk[ob.name]]) for ob in cameras]
        )
        labels.append(
            [f"{ob.name}    {100 * result[ob.name]['iou']:.1f}%" for ob in cameras]
        )
    save(
        board(
            rows,
            labels,
            who["stem"] + "    /    Stance only, then shape and stance",
            462,
        ),
        tag,
    )
    op, q = catmull(len(v), body_quads())
    verts = op @ unpinch(fit.stance(x))
    art = [
        render(
            1000 * verts,
            triangles(q),
            [0, h * 500, 35],
            span=h * 1070,
            size=(412, 672),
            yaw=yaw,
            pitch=pitch,
            light=light,
        )
        for yaw, pitch, light in [(0, 0, -36), (-42, 6, 43), (90, 0, -44), (157, 4, 50)]
    ]
    save(
        board([art], None, who["stem"] + "    /    Shape controls only", 476),
        tag + "clay",
    )
    write(REVIEW / (tag + ".json"), report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("recipe", type=Path)
    cli.add_argument("label", type=valid)
    cli.add_argument("--profile", type=valid)
    cli.add_argument("--gain", type=float, default=1.0)
    a = cli.parse_args()
    draft(a.recipe, a.label, a.profile, a.gain)
