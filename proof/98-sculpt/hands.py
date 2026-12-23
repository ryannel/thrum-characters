"""Cache observations of individual fingers in the native design windows."""

import numpy as np
from PIL import Image, ImageDraw
from target import HOME, FIT, ROOT, read, write, digest
from details import window
from bind import load
from studio import save, board
from harness.digits import skeleton
from harness.pose import SIDES

HAND = ROOT / ".cache/body83/hand_landmarker.task"
HASH = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def detect():
    import mediapipe as mp

    if digest(HAND) != HASH:
        raise ValueError("Check hand detector")
    path = HOME / "windows/hands.json"
    if path.exists() and read(path)["source"] == digest(path.with_name("index.json")):
        return read(path)["views"]
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND)),
        min_hand_detection_confidence=0.35,
    )
    result = {}
    with mp.tasks.vision.HandLandmarker.create_from_options(opts) as detector:
        for key in FIT:
            result[key] = {}
            for tag in ("_hand", "_other"):
                rgb = window(key, tag)["rgb"]
                variants = []
                for turn in (0, 2, 1, 3):
                    a = np.ascontiguousarray(np.rot90(rgb, turn))
                    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=a)
                    d = detector.detect(img)
                    if not d.hand_landmarks:
                        continue
                    p = np.array(
                        [[pt.x, pt.y, pt.z * a.shape[1]] for pt in d.hand_landmarks[0]]
                    )
                    for _ in range(turn):
                        p[:, :2] = np.column_stack([1 - p[:, 1], p[:, 0]])
                    p[:, :2] = p[:, :2] * rgb.shape[1::-1] - 0.5
                    variants.append(p)
                if variants:
                    result[key][tag] = dict(
                        marks=np.median(variants, axis=0).round(3).tolist(),
                        votes=len(variants),
                    )
                print(key, tag, len(variants), flush=True)
    write(
        path,
        dict(model=HASH, source=digest(path.with_name("index.json")), views=result),
    )
    return result


def project(ob, c, w, v):
    pixels = ob.raw(v, c)
    return ((pixels[:, :2] + 0.5) * w["size"] / ob.size - w["box"][:2]) / (
        w["box"][2:] - w["box"][:2]
    ) * w["rgb"].shape[1::-1] - 0.5


def assign(bones, ob, c):
    opts = read(HOME / "windows/hands.json")["views"][ob.name]
    choices = {}
    for tag, rec in opts.items():
        w = window(ob.name, tag)
        pts = np.array(rec["marks"])
        best = min(
            (
                np.linalg.norm(
                    project(ob, c, w, skeleton(bones, s)) - pts[:, :2], axis=1
                ).mean(),
                s,
            )
            for s in SIDES
        )
        cost, side = best
        if cost < 190 and (side not in choices or cost < choices[side][0]):
            choices[side] = (cost, tag, pts, w, rec["votes"])
    return choices


def chart():
    fit, x = load()
    _, bones = fit.stance(x).single()
    grid = []
    for ob in fit.views:
        c = x[fit.chunk[ob.name]]
        row = []
        selections = assign(bones, ob, c)
        for side in SIDES:
            if side not in selections:
                row.append(Image.new("RGB", (270, 360), "#23252a"))
                continue
            cost, tag, marks, w, votes = selections[side]
            im = Image.fromarray(w["rgb"])
            d = ImageDraw.Draw(im)
            xy = project(ob, c, w, skeleton(bones, side))
            print(
                ob.name,
                side,
                round(cost),
                votes,
                "tip gaps",
                (marks[4::4, :2] - xy[4::4]).round().astype(int).tolist(),
            )
            for p, col in [(marks, "#eaff74"), (xy, "#15587f")]:
                for f in range(5):
                    d.line(
                        [tuple(a) for a in p[[0, *range(1 + f * 4, 5 + f * 4)], :2]],
                        fill=col,
                        width=4,
                    )
                for a, b in p[:, :2]:
                    d.ellipse((a - 8, b - 8, a + 8, b + 8), fill=col)
            row.append(im.resize((270, 360), Image.Resampling.LANCZOS))
        grid.append(row)
    save(
        board([grid[0] + grid[2] + grid[4], grid[1] + grid[3] + grid[5]]),
        HOME / "review/hands.jpg",
        1470,
    )


if __name__ == "__main__":
    detect()
    chart()
