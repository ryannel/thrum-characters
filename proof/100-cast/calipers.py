"""Image-space checks. These are ratios in a projection, never circumferences."""

from cache100 import ROOT, folder, proof, digest, photo, write, read
import sys
import argparse
import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(ROOT / "pipeline"))
from harness.observe import measurements
from h3_colour import pigment
from sheet import board, save


def measure(key, original=None):
    path = folder(key) / "outline.npz"
    orig = proof(key) if original is None else original
    w = round(orig.width * 1344 / orig.height)
    rgb = np.asarray(orig.resize((w, 1344), Image.Resampling.LANCZOS))
    if not path.exists():
        mask, pose, _ = measurements(rgb, False)
        with path.with_suffix(".part").open("xb") as f:
            np.savez_compressed(f, mask=mask, pose=pose)
        path.with_suffix(".part").rename(path)
        write(
            path.with_suffix(".json"), dict(image=digest(photo(key)), data=digest(path))
        )
    rec = read(path.with_suffix(".json"))
    if rec["data"] != digest(path) or rec["image"] != digest(photo(key)):
        raise ValueError("Check replay")
    with np.load(path) as a:
        mask = a["mask"]
        pose = a["pose"]
    return rgb, mask, pose


def person(key, size, original=None):
    """Trace the person without dilating or identifying the colour of any clothing."""
    _, mask, _ = measure(key, original)
    return cv2.resize(mask.astype("f"), size, interpolation=cv2.INTER_AREA) >= 0.5


def gauge(key):
    rgb, mask, p = measure(key)
    yy, xx = np.where(mask)
    h = np.ptp(yy) + 1
    bottom = yy.max()
    blue = pigment(rgb) & mask
    top = (np.arange(len(rgb)) - yy.min()) / h
    widths = []
    overlay = rgb.copy()
    shoulder = p[[11, 12], 1].mean()
    hip = p[[23, 24], 1].mean()
    for title, select in [
        ("top", blue & ((top > 0.15) & (top < 0.395))[:, None]),
        ("brief", blue & ((top > 0.4) & (top < 0.645))[:, None]),
    ]:
        if not select.any():
            continue
        row = np.where(select.any(1))[0]
        spans = select.shape[1] - select[row, ::-1].argmax(1) - select[row].argmax(1)
        y = int(row[np.argmin(abs(spans - np.percentile(spans, 95)))])
        x = np.where(select[y])[0]
        widths.append((title, round(float(np.ptp(x) / h), 4)))
        cv2.line(
            overlay,
            (int(x.min()), y),
            (int(x.max()), y),
            (250, 167, 43),
            2,
            cv2.LINE_AA,
        )
    cv2.drawContours(
        overlay,
        cv2.findContours(mask.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[
            0
        ],
        -1,
        (47, 138, 130),
        2,
        cv2.LINE_AA,
    )
    for x, y, v in p[[11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]]:
        if v > 0.36:
            cv2.circle(overlay, (round(x), round(y)), 4, (190, 76, 45), -1)
    return dict(
        height=int(h),
        bounds=[int(yy.min()), int(bottom)],
        shoulder_hip=round(float((hip - shoulder) / h), 3),
        blue_percent=round(float(blue.sum() / mask.sum() * 100), 2),
        **dict(widths),
    ), Image.fromarray(overlay)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label")
    cli.add_argument("names", nargs="+")
    a = cli.parse_args()
    row = []
    for k in a.names:
        m, im = gauge(k)
        print(k, m, flush=True)
        row.append(im)
    save(
        board([row], [a.names], "Nessa     /     Projected coverage and stance", 740),
        a.label,
    )
