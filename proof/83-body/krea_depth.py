"""One fixed articulated pose observed by several cameras. Guide only."""

import numpy as np
from PIL import Image
from h3_pose_study import source, body, orbit, raster
from krea import INPUT, graph
from krea_ciara import studio

CAMERAS = {
    "front": (0, 0),
    "quarter": (45, 0),
    "profile": (90, 0),
    "rear": (180, 0),
    "low": (0, -35),
    "under": (135, -50),
    "high": (45, 40),
}


def guide(name):
    yaw, pitch = CAMERAS[name]
    xyz, _ = body("low")
    t = source()[1]
    q = xyz @ orbit(yaw, pitch).T
    # Perspective, centre on the body. Project before fitting the frame.
    w, h = 1024, 1792
    distance = 24 if pitch else 65
    q[:, :2] *= distance / (distance - q[:, 2:])
    scale = min(0.90 * h / np.ptp(q[:, 1]), 0.91 * w / np.ptp(q[:, 0]))
    q[:, :2] = (q[:, :2] - (q[:, :2].max(0) + q[:, :2].min(0)) / 2) * [
        scale,
        -scale,
    ] + [w / 2, h / 2]
    hit, _, depth = raster(q, t, w, h)
    visible = hit >= 0
    z = depth[visible]
    out = np.zeros_like(hit, dtype="uint8")
    out[visible] = np.rint(105 + 150 * (z - z.min()) / np.ptp(z))
    Image.fromarray(out).save(INPUT / f"depth{name}.png")


def prompt(name):
    yaw, pitch = CAMERAS[name]
    wording = studio(yaw)
    if pitch:
        camera = (
            "a worm's-eye view from below her feet looking steeply upward, soles and chin seen from underneath"
            if pitch < 0
            else "the camera high above her head looking down at her from above"
        )
        wording = wording.replace(
            "the camera at her hip height and perfectly level, lens horizontal, not tilted",
            camera,
        )
    return wording


if __name__ == "__main__":
    INPUT.mkdir(exist_ok=True, parents=True)
    for name in CAMERAS:
        guide(name)
        graph(
            "d" + name,
            name,
            "depth",
            height=1792,
            width=1024,
            seed=707,
            wan=True,
            steps=12,
            prompt=prompt(name),
        )
    graph(
        "lowplain",
        mode="plain",
        height=1792,
        width=1024,
        seed=707,
        wan=True,
        steps=12,
        prompt=prompt("low"),
    )
