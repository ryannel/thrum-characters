"""Show what an extra standing profile changes on the connected cage."""

import argparse
import numpy as np
from PIL import Image, ImageDraw
from cache100 import REVIEW, read, write, verify, valid
from calipers import measure
from draft_body import extended, body_quads, catmull, unpinch
from harness.open_pose import OpenPose, OPEN
from harness.sagittal import (
    distribution,
    section_error,
    sections,
    torso_weights,
    STATIONS,
    project_profile,
)
from sheet import save, face, INK, PAPER


def side(key, h):
    return project_profile(measure(key)[1], h)


def model(s, x, h):
    stance = OpenPose(s, x[None, : s.n], x[None, s.n : s.n + len(OPEN)])
    op, q = catmull(len(s.skin), body_quads())
    trunk = torso_weights(s.skin, s.bones)
    return sections(op @ unpinch(stance), q, op @ trunk, h)


def measures(edge, goal):
    return dict(
        widths_mm=(1000 * distribution(edge)).round(2).tolist(),
        **section_error(edge, goal),
    )


def summary(keys, reference, label, height):
    original = side(reference, height)
    numbers = dict(
        reference=dict(sha=verify(reference)["sha"], **measures(original, original))
    )
    fig = Image.new("RGB", (1150, 600), INK)
    draw = ImageDraw.Draw(fig)

    def text(x, y, s, c=PAPER, f=18):
        draw.text((x, y), s, font=face(f, f >= 22), fill=c)

    text(32, 23, "Sagittal depth    /    Torso sections at a common height", f=26)
    text(
        32,
        62,
        "Apparent depth in mm     ·     The profile photograph has unknown perspective",
    )
    xs = np.interp(STATIONS, [0.208, 0.55], [96, 1107])
    ys = lambda a: 466 - (a * 1000 - 155) * 1.79
    for v in [160, 200, 240, 280, 320]:
        y = ys(0.001 * v)
        draw.line((84, y, 1102, y), fill=(59, 74, 79), width=1)
        text(33, y - 11, str(v))
    for lab, x in zip(["Chest", "Waist", "Hips"], [0.26, 0.37, 0.474]):
        loc = np.interp(x, STATIONS, xs)
        draw.line((loc, 157, loc, 468), fill=(76, 93, 99))
        text(loc - 22, 480, lab)
    trace = (STATIONS >= 0.208) & (STATIONS <= 0.55)
    data = [original]
    colors = [
        (234, 229, 214),
        (241, 139, 92),
        (87, 206, 206),
        (170, 159, 230),
        (238, 198, 92),
    ]
    names = ["Krea side", "Six cameras"]
    for key in keys:
        d = read(REVIEW / (key + ".json"))
        subject = d["subject"]
        if read(REVIEW / (keys[0] + ".json"))["record"] != d["record"]:
            raise ValueError("Different cameras")
        if "lateral" in d:
            if verify(d["lateral"]["job"])["sha"] != d["lateral"]["sha"]:
                raise ValueError("Check profile")
            names.append("Profile × " + format(d["lateral"]["strength"], "g"))
        s = extended(
            dict(frame=subject["frame"], years=subject["years"], height=height)
        )
        record = d["shape"]
        edge = model(s, np.array(record["x"]), height)
        data.append(edge)
        numbers[key] = dict(
            mean_iou=round(
                float(np.mean([row["iou"] for row in record["metrics"].values()])), 5
            ),
            **measures(edge, original),
        )
        print(key, numbers[key])
    for col, name, e, i in zip(colors, names, data, range(len(names))):
        x = 36 + i * (1090 // len(names))
        text(x, 107, name, col, 19)
        widths = e[:, 1] - e[:, 0]
        draw.line(
            list(zip(xs[trace].tolist(), ys(widths)[trace].tolist())), fill=col, width=3
        )
    text(
        33,
        537,
        "Resting subject in profile. The arm is excluded from rig sections and can obscure the photo.",
    )
    text(
        33,
        564,
        "Each trial uses the same rig and the same six stance views. Only the extra profile weight changes.",
    )
    save(fig, label)
    write(REVIEW / (label + ".json"), numbers)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label", type=valid)
    cli.add_argument("reference", type=valid)
    cli.add_argument("keys", type=valid, nargs="+")
    cli.add_argument("--height", type=float, required=True)
    arg = cli.parse_args()
    summary(arg.keys, arg.reference, arg.label, arg.height)
