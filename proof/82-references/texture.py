"""Measure registered colour samples. No texture synthesis or generative upsampling."""

import json
import cv2
import numpy as np
from bank import REVIEW, read, filehash, LOCK, verify
from measure import distance

# A square cheek window in pupil units, sampled at the same comparison scale.
RATE = 512
HALF = 128
TRIM = 36
SHIFT = 23
BANDS = {"broad": (10.0, 32.0), "middle": (3.0, 10.0), "fine": (0.8, 3.0)}


def sheet(name, role):
    key = read(REVIEW / "catalog.json")[name][role]["key"]
    p = REVIEW / (key + ".json")
    if filehash(p) != key:
        raise ValueError(f"Changed record {key}")
    row = read(p)
    spec = read(LOCK)[name][role]
    verify(name, role, spec)
    if row["inputs"] != spec:
        raise ValueError("Stale bank")
    return row, key


def rgb(frame, channel="colour"):
    p = REVIEW / frame["images"][channel]
    if filehash(p) != p.stem:
        raise ValueError(f"Changed sample {p}")
    return cv2.imread(str(p))[:, :, ::-1].copy()


def cheek(source, face, sign):
    """Register by the pupils alone. Preserve the independent left and right regions."""
    y, x = np.mgrid[-HALF:HALF, -HALF:HALF].astype("f") / RATE
    x += 0.55 * sign
    y += 0.4
    a, b = face["axis"]
    u, v = face["eyes"]
    px = (x * a - y * b) * face["pupil"] + u
    py = (y * a + x * b) * face["pupil"] + v
    if (
        px.min() < 0
        or py.min() < 0
        or px.max() >= source.shape[1] - 1
        or py.max() >= source.shape[0] - 1
    ):
        raise ValueError("Clipped texture sample")
    return cv2.remap(source.astype("f"), px, py, interpolation=cv2.INTER_CUBIC)


def sample(row):
    frame = row["frames"]["Front"]
    face = frame["face"]
    if not face:
        raise ValueError("No face in " + row["name"] + " " + row["role"])
    colour = rgb(frame)
    return dict(face=face, cheeks=[cheek(colour, face, k) for k in [-1, 1]])


def bandpass(chip, scales):
    gray = cv2.cvtColor(chip, cv2.COLOR_RGB2GRAY)
    return cv2.GaussianBlur(gray, (0, 0), scales[0]) - cv2.GaussianBlur(
        gray, (0, 0), scales[1]
    )


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).mean() / max(1e-8, a.std() * b.std()))


def common(a, b):
    bands = [
        {k: bandpass(chip, scales) for k, scales in BANDS.items()} for chip in (a, b)
    ]
    # Select translation using only coarse structure. Fine texture cannot steer alignment.
    left = TRIM - SHIFT
    scores = cv2.matchTemplate(
        bands[1]["broad"][left:-left, left:-left],
        bands[0]["broad"][TRIM:-TRIM, TRIM:-TRIM],
        cv2.TM_CCOEFF_NORMED,
    )
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    dy, dx = int(y) - SHIFT, int(x) - SHIFT
    return dict(
        offset=[dx, dy],
        **{
            k: correlation(
                bands[0][k][TRIM:-TRIM, TRIM:-TRIM],
                bands[1][k][TRIM + dy : dy - TRIM, TRIM + dx : dx - TRIM],
            )
            for k in BANDS
        },
    )


def control(chip, pupil):
    n = max(1, round(2 * HALF * pupil / RATE))
    if n >= 2 * HALF:
        return chip
    return cv2.resize(
        cv2.resize(chip, (n, n), interpolation=cv2.INTER_AREA),
        (2 * HALF, 2 * HALF),
        interpolation=cv2.INTER_CUBIC,
    )


def compare(original, trial):
    base, test = original["cheeks"], trial["cheeks"]
    size = trial["face"]["pupil"]

    def summarise(items):
        return {k: round(float(np.mean([m[k] for m in items])), 4) for k in BANDS}

    actual = [common(a, b) for a, b in zip(base, test)]
    return dict(
        landmarkError=distance(original["face"], trial["face"]),
        eyes=size,
        mouth=trial["face"]["mouth"],
        rgbDelta=np.mean(
            [np.median(b - a, axis=(0, 1)) for a, b in zip(base, test)], axis=0
        )
        .astype(float)
        .round(2)
        .tolist(),
        correlation=summarise(actual),
        shifts=[m["offset"] for m in actual],
        opposite=summarise(
            [common(a, b[:, ::-1].copy()) for a, b in zip(base, test[::-1])]
        ),
        downsample=summarise([common(a, control(a, size)) for a in base]),
        contrast={
            k: round(
                float(
                    np.mean(
                        [bandpass(a, v)[TRIM:-TRIM, TRIM:-TRIM].std() for a in test]
                    )
                ),
                3,
            )
            for k, v in BANDS.items()
        },
    )


def report(name, roles):
    data = {role: sheet(name, role) for role in ["head", *roles]}
    samples = {k: sample(row) for k, (row, _) in data.items()}
    return dict(
        inputs={k: v[1] for k, v in data.items()},
        head={k: compare(samples["head"], v) for k, v in samples.items()},
    )


if __name__ == "__main__":
    import sys

    print(json.dumps(report(sys.argv[1], sys.argv[2:]), indent=2))
