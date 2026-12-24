"""Both outer-eye regions through the fitted camera, before any material shading."""

from time import monotonic
import argparse
import numpy as np
from target import HOME, SUBJECT, write, digest
from inspect_master import evaluated, bpy
from perform import setup, change
from response100 import load_recipe, fitted_photo, project
from wrinkle100 import LABEL
from cache100 import valid, proof
from studio import save, board
from harness.stage import apply
from portraits import capture


def inspect(label, level=4, state="smile", width=480, output="corners"):
    start = monotonic()
    path = HOME / valid(label)
    recipes, args, raw, cam = load_recipe(label)
    keys, _, _, _, _ = setup(path, level)
    ctrl = recipes["actions"][state]["controls"]
    live = change(keys, ctrl)
    body = bpy.data.objects["Master"]
    mod = body.modifiers[LABEL]
    mod.show_viewport = False
    try:
        mute, tri, r = evaluated(1)
    finally:
        mod.show_viewport = True
    if live.shape != mute.shape:
        raise ValueError("Changed topology")
    offset = np.array([0, float(raw["ground"]), 0])
    diff = np.linalg.norm(live - mute, axis=1)
    high = (live[tri, 1].min(1) > 1500) & (live[tri, 2].min(1) > 15)
    tri, r = tri[high], r[high]
    uses = np.unique(tri[r == 0])
    uv = cam.project(live[uses] + offset)[:, :2]
    frame = args["actions"][state]
    ref = proof(frame["key"])
    warp = np.array(frame["warp"])
    m = apply(warp, capture(frame["key"])["marks"][:, :2] * ref.size - 0.5)
    size = (width, int(width * 0.69))
    pitch = float(raw["pitch"])
    span = 31.0
    rows = []
    report = []
    for i, sign in ((33, -1), (263, 1)):
        center = m[i] + [sign * 1.65 / pitch, 2.4 / pitch]
        photo = fitted_photo(ref, warp, center, pitch, span, size)
        row = [photo]
        for x, azimuth in ((mute, sign * 58), (live, sign * 58), (live, -sign * 58)):
            row.append(
                project(x + offset, tri, r, cam, center, pitch, span, size, azimuth)
            )
        rows.append(row)
        a = (uv - m[i]) * pitch * [sign, 1.0]
        strip = (
            (a[:, 0] > 1.5)
            & (a[:, 0] < 15.5)
            & (a[:, 1] > -8.5)
            & (a[:, 1] < 10.0)
            & (live[uses, 2] > 77)
        )
        active = diff[uses[strip]]
        stats = dict(
            landmark=i,
            n=len(active),
            above_50um=int((active > 0.05).sum()),
            percentile_mm=np.percentile(active, [50, 90, 99, 100]).round(5).tolist(),
        )
        report.append(stats)
        print(stats, flush=True)
    tag = valid(output) + str(level)
    save(
        board(
            rows,
            ["Expression", "Layer off", "Geometry only", "Opposite key"],
            f"{SUBJECT.title}   /   Both eye corners   ·   {state}",
        ),
        path / (tag + ".jpg"),
        2770,
    )
    write(
        path / (tag + ".json"),
        dict(
            source=digest(path / SUBJECT.blend),
            level=level,
            state=state,
            windows=report,
            seconds=round(monotonic() - start, 3),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--label", required=True)
    cli.add_argument("--level", type=int, default=4)
    cli.add_argument("--state", default="smile")
    cli.add_argument("--output", default="corners")
    inspect(**vars(cli.parse_args()))
