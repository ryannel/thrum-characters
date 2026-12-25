"""Additional oblique stress views at the mouth, independent of photo framing."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from cache100 import valid
from target import write
from correspond import BASE
from seal_check import CLOSED, paint, label, BG, INK, AMBER
from registered import performance, recorded
from harness.stage import Lens
from inspection.plane import Plane
from inspection.projection import draw
from inspection.seal_visibility import measure
from mouth import material_rows, label_mesh


YAW = (-62, -44, -15, 16, 43, 61)
PITCH = (-48, -40, -23, -11, 7, 25)


def run(tag, master, levels=(0, 1, 2), step=0.06, gate=False):
    begin = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    _, d, _ = recorded("angles")
    site = d["limit"][[474, 493]].mean(0)
    size = tuple(map(int, np.rint([84.0 / step, 32.0 / step])))
    records = {}
    failures = []
    for level in levels:
        table = {}
        for i, (act, pose) in enumerate(performance(master, CLOSED[1:], level)):
            if not i:
                band = material_rows(pose)
                sha = pose.sha
            for name, points in ([("rest", pose.neutral)] if not i else []) + [
                (act, pose.action)
            ]:
                w, h = 228, 115
                plate = Image.new("RGB", (w * len(YAW), h * len(PITCH) + 32), BG)
                ink = ImageDraw.Draw(plate)
                label(
                    ink,
                    (7, 2),
                    f"{master}   /   {name}   /   level {level}     •     yaw, pitch     /     oral area in mm²",
                    18,
                    INK,
                    True,
                )
                rows = []
                for b, pitch in enumerate(PITCH):
                    for a, yaw in enumerate(YAW):
                        R = (
                            Rotation.from_euler("YX", [yaw, -pitch], degrees=True)
                            .as_matrix()
                            .T
                        )
                        c = Lens(
                            np.array(size),
                            R,
                            site,
                            1.0 / step,
                            (np.array(size) - 1.0) * 0.5,
                            0.0,
                        )
                        plane = Plane(c.center, step, size, step)
                        im = draw(c, plane, points, pose.tri, pose.part)
                        lining = label_mesh(im, pose.tri, band) == 4
                        row = measure(im.part, step, lining)
                        rows.append(dict(yaw=yaw, pitch=pitch, **row))
                        bad = row["state"] != "occluded"
                        if bad:
                            failures.append(
                                (level, name, yaw, pitch, row["areas"]["oral"]["area"])
                            )
                        pic = paint(im, lining).resize(
                            (w - 3, h - 26), Image.Resampling.LANCZOS
                        )
                        x, y = a * w, b * h + 32
                        plate.paste(pic, (x, y))
                        label(
                            ink,
                            (x + 6, y + h - 25),
                            f"{yaw:+}, {pitch:+}      {row['areas']['oral']['area']:.3f}",
                            16,
                            AMBER if bad else INK,
                        )
                table[name] = rows
                plate.save(out / f"l{level}_{name}.png")
                print(
                    level,
                    name,
                    "failed",
                    len(failures),
                    round(monotonic() - begin, 2),
                    flush=True,
                )
        records[str(level)] = table
    write(
        out / "audit.json",
        dict(
            master=master,
            asset=sha,
            step=step,
            site=site.tolist(),
            levels=records,
            failures=failures,
            seconds=round(monotonic() - begin, 2),
        ),
    )
    if gate and failures:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("master")
    cli.add_argument(
        "--levels", type=int, nargs="+", choices=[0, 1, 2], default=[0, 1, 2]
    )
    cli.add_argument("--step", type=float, default=0.06)
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
