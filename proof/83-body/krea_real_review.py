"""Private, read-only analysis and review of the returned image samples."""

from functools import lru_cache
import sys
import os
from urllib.parse import urlencode

import cv2
import numpy as np
from PIL import Image
from krea_real_pod import ROOT, audit
from krea_tint import read, digest, exact, encode
from krea_review import detect, distance, exposure, neck_shade, URL, publish
from krea_cast_review import level, skin
from krea_fill_audit import small_marks

os.environ["THRUM_OFFLINE"] = "1"
REGIONS = (
    (-0.29, -0.77, 0.29, -0.51),
    (-0.76, 0.245, -0.47, 0.5),
    (0.47, 0.245, 0.76, 0.5),
)


def region_slices(d):
    for rect in REGIONS:
        x, t, r, b = np.rint((np.array(rect) + 1.25) * d).astype(int)
        yield np.s_[t:b, x:r]


def normalized(img, face, ipd):
    if face["pupil"] > ipd * 1.35:
        # Filter first for downsampling, to avoid registering a sharp alias as a new freckle.
        z = face["pupil"] / ipd
        arr = cv2.GaussianBlur(np.asarray(img), (0, 0), z * 0.39)
        return level(arr, face, ipd)
    return level(img, face, ipd)


def compare_skin(src, dst, d=144):
    """Report mark correspondence, separately from contrast. No output image is changed."""
    a, b = [cv2.cvtColor(n.astype("float32"), cv2.COLOR_RGB2GRAY) for n in (src, dst)]
    high = [
        cv2.GaussianBlur(n, (0, 0), max(0.6, d * 0.0045))
        - cv2.GaussianBlur(n, (0, 0), d * 0.024)
        for n in [a, b]
    ]
    parts = []
    off = max(1, int(round(0.046 * d)))
    for cut in region_slices(d):
        target = high[0][cut]
        window = high[1][tuple(slice(s.start - off, s.stop + off) for s in cut)]
        c = cv2.matchTemplate(window, target, cv2.TM_CCOEFF_NORMED)
        parts.append([round(float(c[off, off]), 4), round(float(c.max()), 4)])
    return dict(
        corr=round(float(np.mean(parts, axis=0)[0]), 4),
        best=round(float(np.mean(parts, axis=0)[1]), 4),
        parts=parts,
    )


def values(pic, face):
    eyes = list(map(round, [*face["eyes"], face["pupil"]]))
    rms = {}
    for d in (144, 288, 384):
        if face["pupil"] >= d * 0.95:
            rms[str(d)] = round(
                float(
                    np.mean([r["detailRMS"] for r in skin(normalized(pic, face, d), d)])
                ),
                3,
            )
    v = dict(detailRMS=rms, marks=small_marks(pic, face))
    try:
        v["exposure"] = exposure(pic, eyes)
        v["underChin"] = neck_shade(pic, eyes)
    except ValueError:
        pass
    return v


def body_face(pic, location=None):
    w, h = pic.size
    a = np.asarray(pic)
    if location:
        return detect(a, location)
    for left, span, down in [(0.29, 0.42, 0.265), (0.2, 0.6, 0.34), (0.38, 0.30, 0.22)]:
        f = detect(a, [round(left * w), 0, round(span * w), round(h * down)])
        if (
            f
            and 0.048 * h < f["eyes"][1] < 0.27 * h
            and 0.012 * h < f["pupil"] < 0.065 * h
        ):
            return f
    return None


def path(n):
    return ROOT / (n + ".png")


@lru_cache(maxsize=240)
def measurements(n, kind="head"):
    row = read(ROOT / (n + ".receipt"))
    p = path(n)
    if digest(p) != row["photo"]:
        raise ValueError("Check original " + n)
    f = ROOT / (n + "." + kind + "-stats")
    if f.exists():
        a = read(f)
        if a["photo"] != row["photo"]:
            raise ValueError("Review metrics for " + n)
        return a
    v = {k: row[k] for k in ("graph", "size", "photo")}
    if kind == "plain":
        return v
    pic = Image.open(p).convert("RGB")
    face = detect(np.asarray(pic)) if kind == "head" else body_face(pic)
    v["face"] = face
    if face:
        v.update(
            pupil=face["pupil"],
            mouthRatio=round(face["mouth"] / face["pupil"], 4),
            eyes=face["eyes"],
        )
        if kind == "head":
            v.update(values(pic, face))
        target = read(ROOT.parent / "variation/plain.metrics")["face"]
        v["a1Gap"] = distance(target, face)
    exact(f, encode(v), True)
    return v


def matched(n, m):
    src, dst = [measurements(t) for t in (n, m)]
    if not (src.get("face") and dst.get("face")):
        return {}
    res = dict(gap=distance(src["face"], dst["face"]))
    with Image.open(path(n)) as a, Image.open(path(m)) as b:
        for d in (144, 288, 384):
            if min(x["pupil"] for x in (src, dst)) >= 0.95 * d:
                vals = [
                    normalized(im.convert("RGB"), r["face"], d)
                    for im, r in [(a, src), (b, dst)]
                ]
                res[str(d)] = compare_skin(*vals, d)
    return res


def show(kind, ref, names):
    print(
        "sample / px between eyes / A1 gap / mouth per eye span / horizontal EV / chin EV / variation at 144-288-384 / fine correlation / with shift 144 / 288 / eye centre"
    )
    for n in names:
        if not (ROOT / (n + ".receipt")).is_file():
            continue
        r = measurements(n, kind)
        if r.get("face"):
            comp = matched(ref, n) if kind == "head" else {}
            print(
                n,
                r["pupil"],
                r["a1Gap"],
                r["mouthRatio"],
                r.get("exposure", {}).get("side"),
                r.get("underChin", {}).get("stop"),
                list(r.get("detailRMS", {}).values()),
                *[
                    (v.get("corr"), v.get("best"))
                    for v in [comp.get("144", {}), comp.get("288", {})]
                ],
                r["eyes"],
                flush=True,
            )
        else:
            print(n, "no stable landmark result", flush=True)


def publish_pair(kind, names):
    values = {n: "quality/" + n for n in names}
    rows = {label: measurements(n, kind) for n, label in values.items()}
    for n in names:
        audit(n)
    key = publish("proposals", values, rows)
    return (
        URL
        + key
        + "&"
        + urlencode(dict(b=key, u=names[0], v=names[1], region="Fit", free=1))
    )


if __name__ == "__main__":
    action, kind, *names = sys.argv[1:]
    if action == "publish":
        print(publish_pair(kind, names))
    elif action == "show":
        show(kind, names[0], names)
    else:
        raise ValueError(action)
