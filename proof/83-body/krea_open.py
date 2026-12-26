"""Use the pose study's Open hands and Tilted 10, plus the two level back diagonals."""

from h3_pose_study import source, scene, body, POSES, raster, EXTRA
from krea import graph, INPUT
from PIL import Image
from krea_test import capture, CAMERAS
import numpy as np

VIEWS = {
    "front": (0, 0),
    "quarter": (45, 0),
    "rightquarter": (-45, 0),
    "rear": (180, 0),
    "right": (-90, 0),
    "profile": (90, 0),
    **{k.lower(): v for k, v in EXTRA.items()},
    "backleft": (135, 0),
    "backright": (-135, 0),
}
LABELS = [
    "Front",
    "L 45",
    "R 45",
    "Rear",
    "Right",
    "Left",
    "Low L",
    "Low R",
    "Top L",
    "Top R",
    "L 135",
    "R 135",
]
CAMERAS.update(VIEWS)


def draw(name):
    xyz, _ = body(*POSES["open"])
    _, q, w, h = scene(xyz, VIEWS[name], 1024)
    hit, _, depth = raster(q, source()[1], w, h)
    visible = hit >= 0
    z = depth[visible]
    out = np.zeros((h, w), np.uint8)
    out[visible] = np.rint(105 + 150 * (z - z.min()) / np.ptp(z))
    Image.fromarray(out).save(INPUT / f"depthopen{name}.png")


def plan(prefix, view, w=768, seed=707):
    other = prefix.startswith("control")
    draw(view)
    text = capture(view, other).replace(
        "arms spread diagonally", "elbows bent and hands held forward"
    )
    graph(
        prefix + view,
        "open" + view,
        "depth",
        width=w,
        height=w * 3 // 2,
        seed=seed,
        wan=True,
        steps=8,
        prompt=text,
    )


if __name__ == "__main__":
    for prefix in ("orla", "control", "repeat", "controlrepeat"):
        for view in list(VIEWS)[: 12 if prefix == "orla" else 10]:
            plan(prefix, view)
    plan("native", "front", 2048)
    for view in ("right", "profile"):
        graph(
            "tight" + view,
            "open" + view,
            "depth",
            width=768,
            height=1152,
            seed=707,
            wan=True,
            steps=8,
            prompt=capture(view, True).replace(
                "arms spread diagonally", "elbows bent and hands held forward"
            ),
            strength=1.2,
        )
