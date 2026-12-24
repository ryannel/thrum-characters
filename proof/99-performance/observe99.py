"""Extract landmarks, expression suggestions and local geometry. Never order images."""

import argparse
import time
import numpy as np
from PIL import Image
from study99 import BANK, BASIC, digest, path, photo, measurement, save_array
from harness.observe import FACE, WEIGHTS
from tiles import network, INPUT, SHAPE, PINS


def features(names, run):
    import mediapipe as mp

    if digest(FACE) != WEIGHTS[FACE]:
        raise ValueError("Changed landmark weights")
    start = time.monotonic()
    task = mp.tasks.vision.FaceLandmarker
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE)),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )
    with task.create_from_options(options) as classifier:
        for key in names:
            file = BANK / key / "features.npz"
            if file.exists() or not run:
                measurement(key, "features")
                continue
            t = time.monotonic()
            im = photo(key)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(im))
            result = classifier.detect(image)
            if len(result.face_landmarks) != 1:
                raise ValueError("Need one face")
            lm = np.array([(p.x, p.y, p.z) for p in result.face_landmarks[0]])
            if lm.shape != (478, 3):
                raise ValueError("Unexpected landmark topology")
            blend = {
                item.category_name: item.score for item in result.face_blendshapes[0]
            }
            matrix = np.asarray(result.facial_transformation_matrixes[0])
            rec = dict(
                source=digest(path(key)),
                model=digest(FACE),
                library=mp.__version__,
                seconds=time.monotonic() - t,
            )
            save_array(
                file,
                rec,
                marks=lm,
                matrix=matrix,
                names=list(blend),
                scores=list(blend.values()),
            )
            print(
                key,
                {
                    k: round(s, 3)
                    for k, s in sorted(blend.items(), key=lambda x: -x[1])[:9]
                },
                flush=True,
            )
    print("features", round(time.monotonic() - start, 3), flush=True)


def pad(image):
    w, h = image.size
    k = int(np.ceil(max(w / 3, h / 4)))
    dx, dy = (3 * k - w) // 2, (4 * k - h) // 2
    box = [dx, dy, w, h, 3 * k, 4 * k]
    im = Image.new("RGB", (3 * k, 4 * k), image.getpixel((1, 1)))
    im.paste(image, (dx, dy))
    return im.resize(INPUT, Image.Resampling.LANCZOS), box


def fields(kind, names, run, device, flips=("raw", "flip")):
    precision = "float16" if device == "mps" else "float32"
    apply = None
    start = time.monotonic()
    for key in names:
        im, box = pad(photo(key))
        for flip in flips:
            tag = kind + "_" + flip
            file = BANK / key / (tag + ".npz")
            if file.exists() or not run:
                measurement(key, tag)
                continue
            if apply is None:
                apply, info = network(kind, device, precision)
                print("loaded", kind, round(time.monotonic() - start, 2), flush=True)
            t = time.monotonic()
            value = apply(im, flip)
            meta = dict(
                source=digest(path(key)),
                kind=kind,
                flip=flip,
                precision=precision,
                env=info,
                model=PINS[kind][0],
                weights=PINS[kind][2],
                seconds=time.monotonic() - t,
            )
            save_array(file, meta, value=value, box=box)
            print(key, tag, value.shape, round(meta["seconds"], 2), flush=True)
    print("seconds", time.monotonic() - start, flush=True)


def pixel_map(box):
    left, top, w, h, sw, sh = box
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    src = (np.stack([xx, yy], -1) + 0.5) / SHAPE[::-1]
    return (src * [sw, sh] - [left, top]) / [w, h]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("kind", choices=["features", "normal", "pointmap"])
    cli.add_argument("names", nargs="*", default=BASIC)
    cli.add_argument("--device", default="mps", choices=["mps", "cpu"])
    cli.add_argument("--run", action="store_true")
    args = cli.parse_args()
    if args.kind == "features":
        features(args.names, args.run)
    else:
        fields(args.kind, args.names, args.run, args.device)
