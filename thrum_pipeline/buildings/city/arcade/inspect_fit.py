"""Review the repeated-shop inference and score it against separate manual observations."""

import cv2
import numpy as np
from ..research.frontage_score import pairwise
from .survey import PPM, HEIGHT, corners

COLOURS = {
    "observed": (140, 242, 80),
    "review": (34, 184, 255),
    "inferred": (223, 84, 255),
}


def diagram(layout, frames, path):
    pitch = layout["lots"][0]["width"]
    bands = []
    for i, record in enumerate(frames):
        a, b = record["range"]
        im = np.full((PPM * HEIGHT, round(layout["length"] * PPM), 3), 21, np.uint8)
        x0 = round(pitch * a * PPM)
        im[:, x0 : x0 + record["pixels"].shape[1]] = record["pixels"]
        for j in range(layout["count"]):
            line = round(j * pitch * PPM)
            cv2.line(im, (line, 0), (line, len(im)), (218, 248, 255), 2)
            for k in range(3):
                slot = layout["openings"][3 * j + k]
                obs = next((v for v in slot["evidence"] if v["view"] == i + 1), None)
                color = COLOURS["inferred"]
                x, z, w, h = slot["box"]
                if i + 1 in slot["support"] and obs:
                    x, z, w, h = obs["box"]
                    color = COLOURS[slot["state"]]
                x += j * pitch
                cv2.rectangle(
                    im,
                    (round((x - w / 2) * PPM), round((HEIGHT - z - h) * PPM)),
                    (round((x + w / 2) * PPM), round((HEIGHT - z) * PPM)),
                    color,
                    3,
                    cv2.LINE_AA,
                )
        bar = np.full((37, im.shape[1], 3), (48, 42, 19), np.uint8)
        for lot in layout["lots"]:
            u = round((int(lot["id"][1:]) - 1) * pitch * PPM)
            cv2.putText(
                bar,
                lot["id"],
                (u + 14, 26),
                cv2.FONT_HERSHEY_DUPLEX,
                0.71,
                (214, 245, 249),
                1,
                cv2.LINE_AA,
            )
        bands.extend([bar, im])
    if not cv2.imwrite(str(path), np.vstack(bands)):
        raise OSError("Could not save the evidence grid")


def compare(layout, record, labels):
    a, b = record["range"]
    matches = []
    seen = []
    width = labels["size"]
    height = record["source_px"][1] * width / record["source_px"][0]
    for i, row in enumerate(labels["frames"], a):
        if i >= b:
            raise ValueError("Score only the labelled interval")
        for level, truth in enumerate(row):
            if truth is None:
                continue
            item = layout["openings"][3 * i + level]
            box = item["box"].copy()
            box[0] += layout["cuts"][i] - layout["cuts"][a]
            uv = corners(record["projection"], box) * width / record["source_px"][0]
            xyxy = np.r_[uv.min(0), uv.max(0)].clip(0, [width, height, width, height])
            overlap = float(pairwise(np.array([truth]), xyxy[None])[0, 0])
            key = f"{item['lot']}.{level}"
            matches.append(
                dict(
                    id=key,
                    overlap=round(overlap, 4),
                    matched=overlap >= 0.5,
                    occluded=key in labels["occluded"],
                    projected=xyxy.round(2).tolist(),
                    truth=truth,
                )
            )
            if overlap >= 0.5:
                seen.append(key)
    return dict(
        matches=matches,
        hit=len(seen),
        total=len(matches),
        by_floor=[
            [
                sum(r["matched"] for r in matches if r["id"].endswith(str(j))),
                sum(r["id"].endswith(str(j)) for r in matches),
            ]
            for j in range(3)
        ],
        missed=[r["id"] for r in matches if not r["matched"]],
    )
