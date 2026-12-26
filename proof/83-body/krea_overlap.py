"""How much fine detail agrees in overlaps between different native Krea windows?"""

from itertools import combinations
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from krea_catalog import HOME, OUT, CAMERAS, bank, files, digest, verify, DIM, native


def correlation(x, y):
    if x.shape != y.shape or x.size < 2 or x.std() < 1e-6 or y.std() < 1e-6:
        raise ValueError("Check measurement support")
    return round(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]), 5)


def sample(a, b, base, valid):
    """Report unshifted agreement. Subtract the same interpolated body image."""
    if a.shape != b.shape or a.shape != base.shape or valid.shape != a.shape:
        raise ValueError("Check registration")
    if valid.sum() < 4096:
        raise ValueError("Small sample")

    def high(x):
        return x - cv2.GaussianBlur(x, (0, 0), 1.6)

    da, db = high(a - base)[valid], high(b - base)[valid]
    aa, bb = high(a)[valid], high(b)[valid]

    def rms(u):
        return round(float(np.sqrt(np.mean(u**2))), 4)

    if min(da.std(), db.std(), aa.std(), bb.std()) < 0.15:
        return None
    # Separate the agreement at coarser scales from the agreement of the
    # native textures. Downsample both samples identically, then compare
    # only fully included skin blocks at each resolution.
    by_pitch = {}
    height, width = a.shape
    for pitch in (2, 4, 8, 16, 32):
        size = (width // pitch, height // pitch)
        if min(size) < 8:
            continue

        def decimate(arr):
            return cv2.resize(
                arr[: size[1] * pitch, : size[0] * pitch],
                size,
                interpolation=cv2.INTER_AREA,
            )

        allowed = decimate(valid.astype("f")) > 0.99999
        allowed = (
            cv2.erode(
                allowed.astype("uint8"),
                np.ones((5, 5), "uint8"),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 0
        )
        if allowed.sum() < 96:
            continue
        left = high(decimate(a))[allowed]
        right = high(decimate(b))[allowed]
        if min(left.std(), right.std()) > 0.15:
            by_pitch[str(pitch)] = correlation(left, right)
    return dict(
        pixels=int(valid.sum()),
        photo=correlation(aa, bb),
        residual=correlation(da, db),
        firstRMS=rms(da),
        secondRMS=rms(db),
        differenceRMS=rms(da - db),
        byPitch=by_pitch,
    )


def region(view):
    layer = files(view)["eligible"]
    key = "rigfull" if view == "front" else "cycle" + view
    verify(key)
    if view == "front":
        frames = bank.read(HOME / "shapeview.review")["recipe"]["windows"]
        boxes = {k: r["box"] for k, r in frames.items()}
        expected = bank.read(HOME / "front" / "evidence.json")["sha256"]["eligible.png"]
    else:
        boxes = bank.read(HOME / "windows" / (key + ".json"))["jobs"]
        expected = bank.read(OUT / ("colour" + view + ".json"))["photos"]["mask"]
    path = HOME / (layer + ".png")
    if digest(path) != expected:
        raise ValueError("Changed eligibility")
    valid = np.array(Image.open(path)) == 255
    x, y, a, b = native(view)
    valid[: b + 192, max(0, x - 192) : a + 192] = False
    base = (
        Image.open(HOME / (key + ".png"))
        .convert("RGB")
        .resize(DIM, Image.Resampling.LANCZOS)
    )
    jobs = {k: tuple(v * 4 for v in rect) for k, rect in boxes.items()}
    for n in jobs:
        proof = verify(n)
        if proof["samplerCached"] or proof["inputs"] != {
            "study" + key + ".png": digest(HOME / (key + ".png"))
        }:
            raise ValueError(n)
    return jobs, base, valid


@lru_cache(maxsize=7)
def window(name):
    with Image.open(HOME / (name + ".png")) as photo:
        return photo.convert("RGB")


def reading(source, x, y, a, b):
    rgb = np.array(source.crop((x, y, a, b)))
    return cv2.cvtColor(rgb.astype("f"), cv2.COLOR_RGB2GRAY)


def study(view):
    boxes, base, mask = region(view)
    results = []
    for one, two in combinations(sorted(boxes), 2):
        i, j = boxes[one], boxes[two]
        x, y = max(i[0], j[0]) + 32, max(i[1], j[1]) + 32
        a, b = min(i[2], j[2]) - 32, min(i[3], j[3]) - 32
        if min(a - x, b - y) < 40:
            continue
        valid = mask[y:b, x:a].copy()
        if valid.sum() < 4096:
            continue
        valid[:10] = valid[-10:] = False
        valid[:, :10] = valid[:, -10:] = False
        if valid.sum() < 4096:
            continue
        start = reading(base, x, y, a, b)
        tests = [
            reading(window(n), x - k[0], y - k[1], a - k[0], b - k[1])
            for n, k in [(one, i), (two, j)]
        ]
        val = sample(*tests, start, valid)
        if val is not None:
            results.append(dict(names=[one, two], box=[x, y, a, b], **val))
    window.cache_clear()
    return results


def preview(view, example, path):
    boxes, base, mask = region(view)
    x, y, a, b = example["box"]
    support = mask[y:b, x:a]
    span = min(350, (min(a - x, b - y) // 4) * 4)
    score = cv2.boxFilter(
        np.float32(support), -1, (span, span), borderType=cv2.BORDER_CONSTANT
    )
    score[: span // 2] = score[-span // 2 :] = 0
    score[:, : span // 2] = score[:, -span // 2 :] = 0
    cy, cx = np.unravel_index(np.argmax(score), score.shape)
    x += int(cx) - span // 2
    y += int(cy) - span // 2
    pics = [base.crop((x, y, x + span, y + span))]
    for n in example["names"]:
        left, top, _, _ = boxes[n]
        pics.append(
            window(n).crop((x - left, y - top, x - left + span, y - top + span))
        )
    side = 312
    result = Image.new("RGB", (side * 3 + 8, side + 44), "#181B1D")
    draw = ImageDraw.Draw(result)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    for i, (cap, pic) in enumerate(
        zip(["Body enlarged", "Window 1", "Window 2"], pics)
    ):
        result.paste(
            pic.resize((side, side), Image.Resampling.LANCZOS), ((side + 4) * i, 0)
        )
        draw.text(((side + 4) * i + 10, side + 10), cap, fill="#EFF5F4", font=font)
    result.save(path)
    print(view, example["names"], x, y, span)


def review(views=CAMERAS):
    results = {}
    samples = []
    for v in views:
        results[v] = study(v)
        samples.extend(results[v])
        print(v, len(results[v]), flush=True)
    stats = {
        key: np.percentile([row[key] for row in samples], [10, 50, 90])
        .round(4)
        .tolist()
        for key in ["photo", "residual", "firstRMS", "secondRMS", "differenceRMS"]
    }
    pitches = {}
    for k in ("2", "4", "8", "16", "32"):
        vals = [q["byPitch"][k] for q in samples if k in q["byPitch"]]
        if vals:
            pitches[k] = dict(
                count=len(vals),
                values=np.percentile(vals, [10, 50, 90]).round(4).tolist(),
                native=np.percentile(
                    [q["photo"] for q in samples if k in q["byPitch"]], [10, 50, 90]
                )
                .round(4)
                .tolist(),
            )
    data = dict(
        views=results,
        percentiles=[10, 50, 90],
        summary=stats,
        count=len(samples),
        pitch=pitches,
    )
    print(pitches)
    print(stats)
    if tuple(views) == CAMERAS:
        (OUT / "overlaps.json").write_bytes(bank.encode(data))
    return data


if __name__ == "__main__":
    review()
