"""Build a read-only comparison from the approved, local technical evidence.

Only turn silhouettes, front landmarks and design metadata enter this pilot.
Keep the camera archive untouched and separate from any production identity.
"""

from pathlib import Path
import numpy as np
from io import BytesIO
import cv2
import argparse, sys
from cache100 import ROOT, STORE, digest, read, write, exact

sys.path[:0] = [str(ROOT / "proof/82-references"), str(ROOT / "pipeline")]
from sets import inputs, reviewed, load, key
from texture import rgb
from reference_views import mask
from base import config
from harness.observe import detect, POSE

VIEWS = {
    "front": "Front",
    "left": "Left",
    "right": "Right",
    "rear": "Rear",
    "left45": "L 45",
    "right45": "R 45",
    "left135": "L 135",
    "right135": "R 135",
}


def capture(name):
    cap, selection = inputs(name)
    stamp = reviewed()[name]
    if stamp["sources"] != key(cap):
        raise ValueError("Check capture")
    report = load(stamp["report"])
    role = cap["roles"][2]
    record = load(report["keys"][role])
    if selection[role] != record["inputs"]:
        raise ValueError("Stale study")
    recipe = config(name)
    design = dict(
        frame=recipe["frame"], years=recipe["ageYears"], height=report["height"]
    )
    directory = STORE / "body-transfer" / name
    directory.mkdir(exist_ok=True, parents=True)
    pack = directory / "measurements.npz"
    rec = pack.with_suffix(".json")
    if not rec.exists():
        data = {}
        for view, k in VIEWS.items():
            row = record["frames"][k]
            fg = mask(row)
            target = (round(880 * fg.shape[1] / fg.shape[0]), 880)
            data[view] = (
                cv2.resize(fg.astype("f"), target, interpolation=cv2.INTER_AREA) >= 0.5
            )
            if view == "front":
                pts = np.zeros((63, 3))
                result = detect(POSE, rgb(row))
                if not result.pose_landmarks:
                    raise ValueError("Missing front pose")
                xy = np.array(
                    [
                        [p.x * target[0] - 0.5, p.y * target[1] - 0.5, p.visibility]
                        for p in result.pose_landmarks[0]
                    ]
                )
                # MediaPipe to the joint subset used by TurnFit.
                pts[[1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 62, 41]] = xy[
                    [2, 5, 11, 12, 13, 14, 23, 24, 25, 26, 27, 28, 15, 16]
                ]
                data["pose"] = pts
        stream = BytesIO()
        np.savez_compressed(stream, **data)
        exact(pack, stream.getvalue())
        write(
            rec,
            dict(
                subject=name,
                study=stamp["report"],
                role=report["keys"][role],
                design=design,
                data=digest(pack),
            ),
        )
    previous = read(rec)
    if (
        previous["study"] != stamp["report"]
        or previous["role"] != report["keys"][role]
        or previous["data"] != digest(pack)
        or previous["design"] != design
    ):
        raise ValueError("Check cached measurements")
    print(name, design, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("subjects", nargs="+")
    for subject in cli.parse_args().subjects:
        capture(subject)
