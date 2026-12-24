"""Cache native-resolution trace guides and their evidence on the E target."""

from target import HOME, RAW, read, verify, digest, write
from details import window, exposure
from harness.traces import Tracer, Trace
from PIL import Image, ImageDraw
import numpy as np
import time


def generate(label="traces"):
    src = read(HOME / "lock.json")
    key = "front"
    target = exposure(src, key)
    verify(target)
    w = window(key)
    out = HOME / label
    out.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    with Image.open(RAW / target["job"] / "image.png") as original:
        rgb = original.crop(tuple(w["box"])).convert("RGB")
    tr = Tracer(np.asarray(rgb), w["normal"], w["points"])
    curves = tr.run()
    draw = ImageDraw.Draw(rgb)
    record = {}
    bank = {}
    for k, c in curves.items():
        screen = tr.native(c.xy)
        col = "#00c9cc" if k.endswith("lid") or k in ("upper", "lower") else "#287bcc"
        draw.line([tuple(p) for p in screen], fill=col, width=2)
        record[k] = np.percentile(c.support, [5, 50, 95]).round(3).tolist()
        bank[k] = np.c_[c.xy, c.support]
        print(k, record[k])
    c = tr.native(tr.mp[4])
    delta = tr.width * tr.scale
    rgb.crop(
        tuple(
            np.rint([*(c - delta * [1.8, 1.96]), *(c + delta * [1.8, 1.98])]).astype(
                int
            )
        )
    ).save(out / "register.png")
    np.savez(out / "curves.npz", **bank)
    write(
        out / "record.json",
        dict(
            source=src["fingerprint"],
            camera=key,
            unit=tr.unit,
            values=record,
            sha256=digest(out / "curves.npz"),
            seconds=time.monotonic() - t0,
        ),
    )


def traces(label="traces"):
    out = HOME / label
    meta = read(out / "record.json")
    p = out / "curves.npz"
    if (
        meta["source"] != read(HOME / "lock.json")["fingerprint"]
        or digest(p) != meta["sha256"]
    ):
        raise ValueError("Trace source mismatch")
    with np.load(p) as data:
        return {k: Trace(a[:, :2], a[:, 2]) for k, a in data.items()}, meta["unit"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="traces")
    generate(**vars(parser.parse_args()))
