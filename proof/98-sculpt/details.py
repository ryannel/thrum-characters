"""Replay locked camera windows. Independent portrait exposures carry separate lenses."""

import numpy as np
from PIL import Image
from target import HOME, FIT, RAW, read, verify, write, digest
from harness.observe import FACE, detect


def points(im):
    detection = detect(FACE, np.asarray(im.convert("RGB")))
    if detection.face_landmarks:
        return np.array(
            [
                [p.x * im.width, p.y * im.height, p.z * im.width]
                for p in detection.face_landmarks[0]
            ]
        )
    return np.empty((0, 3))


def run():
    bank = read(HOME / "lock.json")
    out = HOME / "windows"
    out.mkdir(exist_ok=True, parents=True)
    imgs = []
    all_views = {}
    for key in FIT:
        lock = bank["frames"][key]
        verify(lock)
        d = RAW / lock["job"]
        field = read(d / "fields.json")
        tiles = read(d / "tiles.json")
        all_views[key] = {}
        with Image.open(d / "image.png") as original:
            for tag in ("_head", "_hand", "_other", "_footA", "_footB", "_crop"):
                src = "fields" if tag in field["regions"] else "tiles"
                region = (field if src == "fields" else tiles)["regions"][tag]
                box = region["box"]
                dst = out / (key + tag + ".npz")
                im = original.crop(tuple(box)).convert("RGB")
                im = im.resize(tuple(region["size"]), Image.Resampling.LANCZOS)
                with np.load(d / (src + ".npz")) as data:
                    normal = data["normal" + tag]
                    z = data["pointmap" + tag][:, :, 2]
                marks = (
                    points(im) if tag == "_head" and key != "rear" else np.empty((0, 3))
                )
                if tag == "_head":
                    print(
                        key,
                        marks.shape,
                        marks[[4, 13, 152, 468, 473], :2].round().astype(int).tolist()
                        if len(marks)
                        else [],
                    )
                    crop = im.crop((64, 82, 704, 852))
                    crop.thumbnail((260, 310), Image.Resampling.LANCZOS)
                    imgs.append(crop)
                np.savez_compressed(
                    dst,
                    box=box,
                    size=original.size,
                    normal=normal.astype("f"),
                    z=z.astype("f"),
                    points=marks,
                    rgb=np.asarray(im),
                )
                all_views[key][tag] = digest(dst)
    write(out / "index.json", dict(source=bank["fingerprint"], fields=all_views))
    sheet = Image.new("RGB", (260 * len(imgs), 310), "#eceae6")
    for i, im in enumerate(imgs):
        sheet.paste(im, (260 * i, 0))
    sheet.save(out / "head.jpg", quality=95, subsampling=0)


def portrait_role(key):
    return "rest" if key == "front" else key


def exposure(lock, key):
    role = portrait_role(key)
    if role in lock.get("portraits", {}):
        return lock["portraits"][role]
    return lock["frames"][key]


def window(key, tag="_head", *, body=False):
    meta = read(HOME / "windows/index.json")
    if meta["source"] != read(HOME / "lock.json")["fingerprint"]:
        raise ValueError("Wrong target")
    p = HOME / "windows" / (key + tag + ".npz")
    role = portrait_role(key)
    if tag == "_head" and not body and role in meta.get("portraits", {}):
        p = HOME / "windows" / ("portrait_" + role + ".npz")
        expected = meta["portraits"][role]
    else:
        expected = meta["fields"][key][tag]
    if digest(p) != expected:
        raise ValueError("Changed window")
    with np.load(p) as data:
        return {k: data[k] for k in data.files}


if __name__ == "__main__":
    run()
