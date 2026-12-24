"""What does an extra profile buy when the opposite angle is never fitted?"""

from time import monotonic
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from cache100 import REVIEW, STORE, digest, valid, write, read
from draft_body import (
    VIEWS,
    extended,
    Camera,
    TurnFit,
    unpinch,
    catmull,
    body_quads,
    triangles,
    render,
    evaluate,
)
from harness.sagittal import (
    distribution,
    section_error,
    sections,
    torso_weights,
    STATIONS,
    project_profile,
    ProfileFit,
)
from sheet import board, save
import argparse

DEV = ("orla", "mara", "ren", "arun", "ivar")
TEST = ("sanaa", "lev")
TRAIN = ("front", "rear", "left45", "right45", "left135", "right135")


def load(subject):
    folder = STORE / "body-transfer" / valid(subject)
    meta = read(folder / "measurements.json")
    if meta["subject"] != subject or meta["data"] != digest(
        folder / "measurements.npz"
    ):
        raise ValueError("Check input")
    with np.load(folder / "measurements.npz") as data:
        return meta, {k: data[k] for k in data.files}


def display(pr, gold, h):
    img = Image.new("RGB", (356, 452), "#28363e")
    d = ImageDraw.Draw(img)
    for edge, col, w in [(gold, "#f1ac69", 5), (pr, "#76ccd4", 3)]:
        centre = np.mean(edge[(STATIONS >= 0.32) & (STATIONS <= 0.40)])
        for k in (0, 1):
            xy = np.column_stack(
                ((edge[:, k] - centre) * 530 + 178, (STATIONS - 0.18) * 940 + 18)
            )
            d.line(list(map(tuple, xy)), fill=col, width=w)
    return img


def sweep(name, levels, tag):
    archive = STORE / "body-transfer" / name
    path = archive / (tag + ".json")
    meta, bank = load(name)
    if path.exists():
        r = read(path)
        if r["metadata"] != meta or r["gains"] != levels or r["solver"] != code():
            raise ValueError("Use a new label")
        return r
    begin = monotonic()
    h = meta["design"]["height"]
    space = extended(meta["design"])
    obs = [
        Camera(
            k,
            dict(
                mask=bank[k],
                pose=bank["pose"] if k == "front" else np.zeros((63, 3)),
                angle=VIEWS[k],
            ),
            h,
        )
        for k in TRAIN
    ]
    fit = TurnFit(space, obs)
    guess, _ = fit.solve("pose", steps=16)
    torso = torso_weights(space.skin, space.bones)
    new, q = catmull(len(torso), body_quads())
    section = project_profile(bank["right"], h)
    # Opposite side only enters the assessment loop below.
    candidates = []
    for weight in levels:
        extra = ProfileFit(space, section, weight) if weight > 0 else None
        x, _ = fit.solve("shape", initial=guess, steps=26, sections=extra)
        v, _ = fit.stance(x).single()
        fitmetrics = evaluate(fit, x, v)
        mesh = new @ unpinch(fit.stance(x))
        actual = sections(mesh, q, new @ torso, h)
        candidates.append((weight, x, fitmetrics, mesh, actual))
    gold = project_profile(bank["left"], h, right=False)
    report = dict(
        metadata=meta,
        gains=levels,
        solver=code(),
        observations=TRAIN,
        source="right",
        test="left",
        between=section_error(section, gold),
        trial=[],
    )
    curves = []
    labels = []
    models = []
    for weight, x, fitmetrics, v, edge in candidates:
        err = section_error(edge, gold)
        score = round(float(np.mean([m["iou"] for m in fitmetrics.values()])), 5)
        record = dict(
            gain=weight,
            shapes=x[: space.n].round(5).tolist(),
            iou=score,
            training=section_error(edge, section),
            test=err,
            widths_mm=(distribution(edge) * 1000).round(2).tolist(),
        )
        report["trial"].append(record)
        print(
            name,
            weight,
            score,
            record["training"]["mean_mm"],
            err["mean_mm"],
            flush=True,
        )
        curves.append(display(edge, gold, h))
        labels.append(
            ("Base" if weight == 0 else f"×{weight:g}") + f"    {err['mean_mm']:.1f} mm"
        )
        models.append(
            render(
                v * 1000,
                triangles(q),
                [0, h * 500, 35],
                span=h * 1080,
                size=(356, 452),
                yaw=-63,
                pitch=6,
                light=43,
            )
        )
    pic = save(
        board(
            [curves, models],
            [labels, [f"{r['iou']:.1%} overlap" for r in report["trial"]]],
            name.title() + "    /    Opposite profile in orange",
            331,
        ),
        tag + name,
    )
    report["image"] = digest(pic)
    report["seconds"] = round(monotonic() - begin, 3)
    write(path, report)
    return report


def code():
    from harness import orbit, sagittal

    return {
        f.name: digest(f)
        for f in map(Path, [__file__, orbit.__file__, sagittal.__file__])
    }


def run(tag, group, gains):
    if not gains or gains[0] != 0 or len(gains) < 2:
        raise ValueError("Compare with baseline")
    names = DEV if group == "dev" else TEST
    report = {}
    for name in names:
        report[name] = sweep(name, gains, tag)
    print(
        "Opposite-profile means",
        np.mean(
            [[r["test"]["mean_mm"] for r in row["trial"]] for row in report.values()], 0
        ),
    )
    write(REVIEW / (valid(tag) + ".json"), report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label", type=valid)
    cli.add_argument("group", choices=("dev", "test"))
    cli.add_argument("--gains", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0])
    a = cli.parse_args()
    run(a.label, a.group, a.gains)
