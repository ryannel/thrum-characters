"""Depth differences with the arbitrary camera offset and apparent size removed."""

from cache100 import verify, read, REVIEW, write, folder, valid, exact
from sensitivity import fetch
from io import BytesIO
import argparse
import numpy as np
from PIL import Image, ImageDraw
from sheet import face, PAPER, INK


def normalize(p, pitch):
    # Horizontal point-map gauge over a central 120-pixel baseline.
    d = p[:, 235:484, 400:487, 0] - p[:, 235:484, 280:367, 0]
    scale = np.median(d, axis=(1, 2)) / 120
    if np.any(scale < 1e-5):
        raise ValueError("Check handedness or missing points")
    z = p[:, :, :, 2]
    base = np.median(z[:, 242:465, 376:392], axis=(1, 2))
    return (base[:, None, None] - z) * (pitch / scale[:, None, None]), base, scale


def deg(a, b):
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-6)
    return np.degrees(np.arccos(np.clip(np.sum(unit(a) * unit(b), axis=-1), -1, 1)))


def profile(a, b, tag, fetch=fetch):
    pitch = []
    for k in (a, b):
        meta = read(folder(k) / "inspection.json")
        if (
            verify(k)["sha"] != meta["source"]
            or max(meta["angle"]) - min(meta["angle"]) > 5
        ):
            raise ValueError("Use a symmetric frontal exposure")
        _, t, _, bottom = meta["margin"]
        pitch.append(1710.0 * 1344 * 0.48 / (1344 - t - bottom) / 1024.0)
    if abs(pitch[0] - pitch[1]) > 0.015:
        raise ValueError("Check framing")
    mpp = float(np.mean(pitch))
    desc = {}
    region = np.s_[258:435, 239:528]
    quant = lambda x: np.round(np.percentile(np.abs(x), [50, 90, 99]), 3).tolist()
    zs, ns = [], []
    for k in (a, b):
        z, offset, scale = normalize(fetch(k, "pointmap"), mpp)
        n = fetch(k, "normal")
        zs.append(z.mean(0))
        ns.append(n.mean(0))
        desc[k] = dict(
            mid_depth_m=offset.tolist(),
            mm_per_px=(1000 * scale).tolist(),
            mirror_depth_mm=quant((z[1] - z[0])[region]),
            mirror_normals_deg=quant(deg(*n)[region]),
        )
    desc["difference_mm"] = quant((zs[1] - zs[0])[region])
    desc["difference_deg"] = quant(deg(*ns)[region])
    desc["pitch_mm"] = mpp
    desc["quantiles"] = [50, 90, 99]
    width, height = 1120, 510
    im = Image.new("RGB", (width, height), INK)
    draw = ImageDraw.Draw(im)

    def label(x, y, s, c=PAPER, f=18):
        draw.text((x, y), s, font=face(f, f >= 22), fill=c)

    cols = [(133, 201, 235), (250, 174, 79)]
    label(26, 21, "Frontal depth estimates    /    Same pose and scale", f=25)
    label(29, 66, a, cols[0])
    label(207, 66, b, cols[1])
    label(455, 66, "Vertical position is depth relative to the centre, in mm")
    for j, row in enumerate((307, 353, 403)):
        left = 60 + j * 354
        label(left, 115, "Section " + str(j + 1), f=19)
        for mm in [-50, -30, -10, 10, 30]:
            y = round(293 - mm * 2.7)
            draw.line((left, y, left + 298, y), fill=(59, 74, 79), width=1)
            label(left - 36, y - 10, str(mm), (174, 184, 184), 15)
        for z, col in zip(zs, cols):
            line = z[row - 3 : row + 4, 239:528].mean(0)
            draw.line(
                [(left + x, round(293 - float(d) * 2.7)) for x, d in enumerate(line)],
                fill=col,
                width=3,
            )
    label(
        27,
        457,
        "Three horizontal sections from the upper torso. No ground-truth depth is available.",
    )
    output = BytesIO()
    im.save(output, "PNG")
    exact(REVIEW / (valid(tag) + ".png"), output.getvalue())
    write(REVIEW / (valid(tag) + ".json"), desc)
    print(desc)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("a")
    cli.add_argument("b")
    cli.add_argument("tag")
    args = cli.parse_args()
    profile(args.a, args.b, args.tag)
