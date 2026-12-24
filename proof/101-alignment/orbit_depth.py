"""Identify the actual orbital tissue exposed through the aperture across gaze."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from gaze_matrix import aim, centers, state
from resolution import Evaluator
from target import read, write, HOME, SUBJECT
from cache100 import valid, ROOT
from archive101 import CACHE
from response100 import load_recipe
from studio import mat
from plates import label, clay, BG, INK, AMBER, MUTED
from harness.socket import lining
from inspection.eye_depth import measure, trace, classify, PALETTE
from inspection.records import Record, contract, signature

BEARINGS = [
    ("front", 0, 0),
    ("slight", 18, -9),
    ("turn", 29, 6),
    ("high", 35, 16),
    ("side", 41, 3),
    ("lower", 42, -17),
]
CHANNELS = {
    "risk": "Exposed deep tissue",
    "tunnel": "Drop over 3 mm",
    "deep": "Past two rings",
}


def sequence(x):
    for k in ("rest", "smile", "sad", "aa"):
        yield k, x.states[k]
    for k, yaw, pitch, u in [
        ("look", 16.0, -14.0, 0.0),
        ("oppose", -16.0, 14.0, 0.0),
        ("half", 0.0, 0.0, 0.5),
        ("shut", 0.0, 0.0, 1.0),
    ]:
        yield k, state(x.states["smile"], yaw, pitch, u)


def plate(master, k, side, views, w=251):
    h = round(w * 0.64)
    img = Image.new("RGB", (3 * (w + 6) + 18, 86 + 2 * (h * 2 + 67)), BG)
    g = ImageDraw.Draw(img)
    label(g, (12, 10), f"{master}    /    {k}    ·    {side} eye", 21, INK, True)
    label(
        g,
        (12, 42),
        "Violet     lid               Teal     eye               Gold     wet rim               Orange     deeper lining",
        15,
        MUTED,
    )
    for i, (tag, frame, step, metrics) in enumerate(views):
        x = 11 + (i % 3) * (w + 6)
        y = 71 + (i // 3) * (h * 2 + 65)
        labels = np.choose(
            (frame.part >= 14).astype(int),
            [np.ones_like(frame.part), np.clip(frame.part.astype(int) - 12, 2, 4)],
        )
        geom = replace(frame, part=labels)
        for j, s in enumerate(
            [clay(geom, step, 41), Image.fromarray(PALETTE[frame.part])]
        ):
            img.paste(s.resize((w, h), Image.Resampling.LANCZOS), (x, y + (h + 3) * j))
        label(
            g,
            (x + 3, y + 2 * h + 9),
            tag.title() + f'     {metrics["risk"]:.2f} mm² exposed',
            15,
            AMBER if metrics["risk"] > 0.18 else INK,
        )
        label(
            g,
            (x + 3, y + 2 * h + 30),
            f'95th percentile drop   {metrics["p95"]:.2f} mm',
            14,
            MUTED,
        )
    return img


def run(master, label_name, level, px, actions):
    start = monotonic()
    out = CACHE / valid(label_name)
    out.mkdir(exist_ok=False)
    rec, options, _, _ = load_recipe(master)
    x = Evaluator(master)
    x.select(level)
    x.close()
    rig = x.rig
    regions = {}
    group = x.neutral[x.tri].mean(1)
    with np.load(HOME / options["src"] / "blink.npz") as bank:
        for i, (side, sign) in enumerate([("Right", -1), ("Left", 1)]):
            rows = bank[side + "rings"]
            inside = lining(x.q, rows[0])
            origin = centers(rig)[i] - x.center
            code = classify(x.q, rows, inside, x.part, x.parent)
            # Keep all occluders in front of this orbit, including the nose.
            keep = (abs(group[:, 1] - origin[1]) < 43) & (x.part <= 3)
            regions[side] = sign, code, origin, keep
    rules = contract(
        [
            Path(__file__),
            Path(__file__).with_name("gaze_matrix.py"),
            ROOT / "pipeline/inspection/eye_depth.py",
            ROOT / "pipeline/inspection/projection.py",
        ]
    )
    book = Record(SUBJECT.stem, master, x.sha, "stress", "orbit", rules)
    frames = {}
    for k, ctrl in sequence(x):
        if actions and k not in actions:
            continue
        aim(rig, ctrl)
        p, t = x.frame(ctrl)
        for side, (sign, code, origin, keep) in regions.items():
            case = book.case(
                k,
                side,
                dict(views=BEARINGS, pose=ctrl, px=px, level=level),
                recipe=signature(ctrl),
            )
            evidence = []
            tris = t[keep]
            ids, tri = np.unique(tris, return_inverse=True)
            tri = tri.reshape(-1, 3)
            vertices = p[ids]
            for tag, yaw, pitch in BEARINGS:
                R = mat(-sign * yaw, pitch)
                frame, step = trace(
                    vertices, tri, code[keep], origin + [0.0, 0.0, 7.0], R, px
                )
                metrics = measure(frame, step)
                evidence.append((tag, frame, step, metrics))
                for name in CHANNELS:
                    error = metrics[name]
                    status = (
                        "failed"
                        if error > 0.65
                        else ("inspect" if error > 0.08 else "close")
                    )
                    book.add(
                        case,
                        tag,
                        name,
                        status,
                        "mm²",
                        error=error,
                        tolerance=0.09,
                        details=metrics,
                    )
                if k == "shut":
                    book.add(
                        case,
                        tag,
                        "globe",
                        "failed" if metrics["globe"] > 0.01 else "close",
                        "mm²",
                        error=metrics["globe"],
                        tolerance=0.01,
                        details=metrics,
                    )
            filename = k + "_" + side + ".jpg"
            plate(master, k, side, evidence).save(
                out / filename, quality=95, subsampling=0
            )
            book.cases[case]["plate"] = filename
            frames[case] = {v[0]: v[-1] for v in evidence}
            print(
                case,
                [round(v[-1]["risk"], 2) for v in evidence],
                round(monotonic() - start, 2),
                flush=True,
            )
    if not frames:
        raise ValueError("Check actions")
    write(out / "trace.json", frames)
    book.save(out, level=level, seconds=round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label_name")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--px", type=int, default=422)
    cli.add_argument("--actions", nargs="+")
    run(**vars(cli.parse_args()))
