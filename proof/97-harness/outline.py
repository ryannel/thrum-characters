"""Private, clothed comparisons. No image bytes leave the local study folder."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2
from scipy.spatial import cKDTree

from measure import CACHE, DEV
from harness.fit import Fitter, edges

BASE = (255, 190, 103)
FIT = (55, 240, 201)
BG = (22, 31, 37)


def font(size, bold=False):
    for path in (
        "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans"
        + ("-Bold" if bold else "")
        + ".ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def fit_data(fitter):
    record = json.loads((fitter.path / "fit.json").read_text())
    if record["source"] != fitter.spec["source"]:
        raise ValueError("Stale study")
    return {
        k: np.array([record[k]["parameters"][j] for j in fitter.vars])
        for k in ("harness", "frame", "fit")
    }


def error(m1, m2, obs):
    """Bidirectional outline distance on a fixed band. Include clothing and gaps."""
    a, b = [obs.metric((edges(mask)[0] + 0.5) / obs.s - 0.5) for mask in (m1, m2)]

    def nearest(x, y):
        level = x[:, 1] / obs.height + 0.5
        use = (level > 0.08) & (level < 0.84)
        return cKDTree(y).query(x[use])[0] * 1000

    d = np.r_[nearest(a, b), nearest(b, a)]
    r = 0.5 + (
        (obs.centre[1] - (np.arange(m1.shape[0]) + 0.5) / obs.s + 0.5)
        * obs.pitch
        / obs.height
    )
    sel = (r > 0.08) & (r < 0.84)
    a, b = m1[sel] > 0, m2[sel] > 0
    return dict(
        meanMm=round(float(d.mean()), 2),
        p90Mm=round(float(np.percentile(d, 90)), 2),
        iou=round(float((a & b).sum() / (a | b).sum()), 4),
    )


def overlay(im, mask, tint):
    pic = np.asarray(im).copy()
    h, w = pic.shape[:2]
    shapes = cv2.findContours(mask.astype("u1"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[
        0
    ]
    for width, colour in [(5, (17, 33, 38)), (3, tint)]:
        for c in shapes:
            if cv2.arcLength(c, True) < 30:
                continue
            u = (
                ((c[:, 0] + 0.5) * [w / mask.shape[1], h / mask.shape[0]] - 0.5)
                .round()
                .astype("i4")
            )
            active = (u[:, 1] > 0.19 * h) & (u[:, 1] < 0.90 * h)
            for s in np.split(u, np.flatnonzero(active[1:] != active[:-1]) + 1):
                if len(s) > 1 and s[0, 1] > 0.19 * h and s[0, 1] < 0.90 * h:
                    cv2.polylines(pic, [s], False, colour, width, cv2.LINE_AA)
    return Image.fromarray(pic)


def panel(folder, views):
    count = 1 + len(views) * 2
    W, H = 488, 1120
    out = Image.new("RGB", (count * W + 12 * (count + 1), H + 200), BG)
    title = ImageDraw.Draw(out)
    x = 18
    title.text(
        (x, 16),
        folder.name.title() + "    /    One rig, same camera and stance",
        font=font(36, True),
        fill="white",
    )
    title.text(
        (x, 68),
        "Lines show the projected body. Distances include the space taken up by clothing.",
        font=font(24),
        fill=(191, 209, 211),
    )
    panels = []
    for name, pair in views.items():
        rgb = Image.open(folder / (name + ".jpg")).convert("RGB")
        width = round(rgb.height * W / H)
        rgb = rgb.crop(
            ((rgb.width - width) // 2, 0, (rgb.width - width) // 2 + width, rgb.height)
        ).resize((W, H), Image.Resampling.LANCZOS)
        if not panels:
            panels.append(("Signed design", rgb, None, None))
        for label, (mask, metric), tint in zip(
            ("Starting rig", "Fitted rig"), pair, (BASE, FIT)
        ):
            width = round(mask.shape[0] * W / H)
            a = (mask.shape[1] - width) // 2
            mask = mask[:, a : a + width]
            panels.append((label, overlay(rgb, mask, tint), tint, metric))
    for j, (label, im, c, score) in enumerate(panels):
        left = 12 + j * (W + 12)
        out.paste(im, (left, 116))
        title.text((left + 5, H + 140), label, font=font(29, True), fill=c or "white")
        if score:
            title.text(
                (left + W - 8, H + 142),
                f"{score['meanMm']:.1f} mm",
                font=font(28),
                fill=(237, 243, 243),
                anchor="ra",
            )
    return out


def evaluate(fitter):
    data = fit_data(fitter)
    out = {}
    views = {}
    for obs in fitter.observations:
        scores = {}
        pairs = []
        for key in ("harness", "frame", "samePose", "fit"):
            p = data[key if key != "samePose" else "fit"].copy()
            if key == "samePose":
                p[: fitter.space.n] = 0.0
            st = fitter.forward(p[None, :], key not in ("harness", "samePose"))
            mask = obs.contour(
                fitter.space, st.vertices(), p[None, fitter.cams[obs.name]]
            )[3]
            score = error(mask, obs.small, obs)
            scores[key] = score
            if key in ("samePose", "fit"):
                pairs.append((mask, score))
        out[obs.name] = scores
        views[obs.name] = pairs
    pic = panel(fitter.path, views)
    pic.save(fitter.path / "outline.jpg", quality=95, subsampling=0)
    pic.thumbnail((1320, 718), Image.Resampling.LANCZOS)
    pic.save(fitter.path / "proof.jpg", quality=94, subsampling=0)
    (fitter.path / "outline.json").write_text(json.dumps(out, indent=2) + "\n")
    for view, methods in out.items():
        print(
            fitter.path.name,
            view,
            *[f"{k} {j['meanMm']} mm" for k, j in methods.items()],
            flush=True,
        )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("names", nargs="*", default=DEV)
    cli.add_argument("--fit", action="store_true")
    args = cli.parse_args()
    for name in args.names:
        f = Fitter(CACHE / name)
        if args.fit:
            f.run()
        evaluate(f)
