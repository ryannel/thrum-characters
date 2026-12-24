"""What the portrait lenses can explain before using the measured normals."""

from cache100 import REVIEW, valid, write
from sheet import board, save
from take100 import portrait_layout
from harness.portrait import calibration, Portrait
from harness.cranial import landmarks, Framing, refine_camera, wrap
from harness.surface import Sensor
from harness.space import BodySpace, BODY
from harness.surface import body_quads
from base import triangles, ramp
import numpy as np
import cv2
from PIL import Image
import argparse

TEST = {
    "front": "clear",
    "left45": "cleft45",
    "right45": "cright45",
    "left": "cleft",
    "right": "cright",
}


def check(views, description, name, guard):
    space = BodySpace(description)
    original = space.geometry(np.zeros(space.n))[:BODY]
    free = ramp(original[747, 1] - 0.030, original[747, 1], original[:, 1])
    q = body_quads()
    v = original.copy()
    tiles = []
    output = {}
    labels = []
    for angle, key in views.items():
        w = portrait_layout(key)
        info = calibration(angle, original, w, 0.063, profile_guard=guard)
        ob = Portrait(angle, info, w)
        s = Sensor(ob, np.array(info["cam"]), {})
        if angle == "front":
            v = original + wrap(original, s, w["points"])(original)
        pivot = np.array(
            [v[133, 0], v[133, 1], (v[133, 2] + v[v[:, 1] > v[747, 1], 2].min()) * 0.5]
        )
        frame = Framing(s, w["points"], pivot, np.zeros(6))
        refine_camera(frame, v, q, free, steps=9, normal=False)
        fitted, delta = frame.fitted()
        seen = ob.raster(v + delta, triangles(q), fitted.cam)[0] >= 0
        row = w["rgb"].copy()
        edges = cv2.findContours(
            seen.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )[0]
        cv2.drawContours(row, edges, -1, (20, 155, 190), 4, cv2.LINE_AA)
        a, b = landmarks()[:, :2].astype(int).T
        p = frame.raw(v[a])[:, :2]
        goal = w["points"][b, :2]
        for x, y in p:
            cv2.circle(row, (round(x), round(y)), 4, (24, 153, 190), -1)
        for x, y in goal:
            cv2.circle(row, (round(x), round(y)), 3, (239, 189, 72), -1)
        gap = np.linalg.norm(p - goal, axis=1) * ob.pitch * 1000
        # A silhouette metric from crown to the measured chin on both sides.
        h = int(np.round(goal[np.where(a == 747)[0][0], 1]))
        mask = ob.mask[:h]
        visible = seen[:h]
        iou = float((visible & mask).sum() / (visible | mask).sum())

        def lateral(img):
            return np.stack(
                [img.argmax(1), img.shape[1] - 1 - img[:, ::-1].argmax(1)], axis=1
            )

        error = np.abs(lateral(mask) - lateral(visible))[mask.any(1) & visible.any(1)]
        mm = float(np.mean(error) * ob.pitch * 1000)
        output[angle] = dict(
            initial=info,
            cam=fitted.cam.tolist(),
            shift=delta.tolist(),
            overlap=iou,
            edge_mm=mm,
            mm=np.percentile(gap, [50, 90]).tolist(),
        )
        tiles.append(Image.fromarray(row).crop((0, 0, row.shape[1], 768)))
        labels.append(f"{angle}    /   {fitted.cam[3]:.1f}°")
        print(
            angle, np.round(fitted.cam, 3), np.round(output[angle]["mm"], 2), flush=True
        )
    save(
        board(
            [tiles],
            [labels],
            "Independent portrait cameras    /    Landmark fit only",
            282,
        ),
        name,
    )
    write(REVIEW / (name + ".json"), output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label", type=valid)
    cli.add_argument("--control", action="store_true")
    a = cli.parse_args()
    check(TEST, dict(frame="female", years=36, height=1.71), a.label, not a.control)
