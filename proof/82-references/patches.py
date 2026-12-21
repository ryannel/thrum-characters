"""Can the same cheek be identified at several spatial scales within the head turn?"""

import argparse
import json
import cv2
import numpy as np
from bank import BANK, REVIEW, updating, image
from texture import (
    BANDS,
    RATE,
    HALF,
    TRIM,
    SHIFT,
    common,
    bandpass,
    rgb,
    sheet,
    correlation,
)
from recipe import DEVELOPMENT, TEST
from sculpt.store import Cache, encode
from capture_light import landmarks

SIDES = {"L 45": 1, "R 45": -1}


def chart(face, side):
    """Fixed front sampling coordinates in units of eye separation."""
    a, b = face["axis"]
    axes = np.array([[a, -b], [b, a]]) * face["pupil"] / RATE
    origin = face["eyes"] + axes @ np.array(
        [0.55 * side * RATE - HALF, 0.4 * RATE - HALF]
    )
    return np.column_stack((axes, origin))


def towards(view, points, other):
    """Local affine map from the front patch to a second camera using anatomy only."""
    ctr = view @ [HALF, HALF, 1]
    d = np.linalg.norm(points - ctr, axis=1)
    pick = np.argsort(d)[:16]
    r = np.column_stack(((points[pick] - ctr), np.ones(len(pick))))
    coefs, _, rank, _ = np.linalg.lstsq(r, other[pick], rcond=None)
    dest = coefs.T
    residual = np.linalg.norm(r @ coefs - other[pick], axis=1)
    if rank != 3 or np.linalg.det(dest[:, :2]) <= 0:
        raise ValueError("Degenerate cheek projection")
    proj = dest[:, :2] @ view
    proj[:, 2] += dest[:, 2] - dest[:, :2] @ ctr
    return proj, round(float(np.median(residual)), 2)


def pull(colour, transform):
    points = (
        np.array([[x, y, 1] for x in [0, 2 * HALF] for y in [0, 2 * HALF]])
        @ transform.T
    )
    if np.any(points < 2) or np.any(points >= np.array(colour.shape[1::-1]) - 2):
        raise ValueError("Clipped cheek")
    return cv2.warpAffine(
        colour,
        transform,
        (2 * HALF, 2 * HALF),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
    ).astype("f")


def control(a, project):
    # Project the *same* patch onto the second native pixel grid, then return
    # to the comparison grid. This control knows the exact affine map.
    at = project.copy()
    at[:, 2] -= np.floor(at[:, 2]) - 2 * HALF
    grid = cv2.warpAffine(
        a,
        at,
        (7 * HALF, 7 * HALF),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return pull(grid, at)


def high(chip):
    gray = cv2.cvtColor(chip, cv2.COLOR_RGB2GRAY)
    return gray - cv2.GaussianBlur(gray, (0, 0), 0.8)


def inspect(a, b, opp, project):
    # Keep the least structured 60% of the *front* window, defined at the
    # middle scale. A scar edge can correlate even at the finest scale.
    mid = bandpass(a, BANDS["middle"])
    power = crop(cv2.GaussianBlur(mid * mid, (0, 0), 6))
    quiet = power <= np.quantile(power, 0.6)
    fine = crop(high(a))[quiet]

    def measure(v):
        q = common(a, v)
        dx, dy = q["offset"]
        micro = high(v)
        near = [
            round(correlation(fine, crop(micro, dx + i, dy)[quiet]), 5)
            for i in [0, 1, 2]
        ]
        return dict(offset=q["offset"], **{k: round(q[k], 5) for k in BANDS}, high=near)

    copy = control(a, project)
    return dict(
        oblique=measure(b), opposite=measure(opp), sameResampled=measure(copy)
    ), copy


def crop(chip, dx=0, dy=0):
    return chip[TRIM + dy : dy - TRIM, TRIM + dx : dx - TRIM]


def stored(cache, chip, offset=(0, 0)):
    # Display the exact pixels and bands used inside the measured windows.
    def save(arr):
        return image(cache, np.rint(crop(arr, *offset)).clip(0, 255).astype("uint8"))

    return dict(
        colour=save(chip),
        micro=save(128 + high(chip) * 56),
        **{
            k: save(128 + bandpass(chip, v) * gain)
            for (k, v), gain in zip(BANDS.items(), [4, 9, 24], strict=True)
        },
    )


def points(colour):
    data = np.asarray(landmarks(colour), float)
    if len(data) < 468:
        raise ValueError("No landmark registration")
    return data[:468]


def evaluate(name):
    row, stamp = sheet(name, "head")
    front = row["frames"]["Front"]
    a = rgb(front)
    pa = points(a)
    cache = Cache(BANK, False)
    frames = {key: {} for key in ["skin-facing", "skin-turned", "skin-repeat"]}
    scores = {}
    for angle, side in SIDES.items():
        other = row["frames"][angle]
        b = rgb(other)
        origin = chart(front["face"], side)
        projection, residual = towards(origin, pa, points(b))
        src = pull(a, origin)
        opposite = pull(a, chart(front["face"], -side))[:, ::-1].copy()
        target = pull(b, projection)
        stats, copy = inspect(src, target, opposite, projection)
        shift = stats["oblique"]["offset"]

        def source(frame, key, transform, delta):
            ctr = transform @ [HALF + delta[0], HALF + delta[1], 1]
            return dict(
                angle=key,
                box=frame["box"],
                pixel=np.rint(ctr).astype(int).tolist(),
                transform=transform.round(6).tolist(),
            )

        scores[angle] = dict(
            **stats,
            landmarkResidualPx=residual,
            boundary=max(map(abs, shift)) == SHIFT,
            pair=[
                source(front, "Front", origin, [0, 0]),
                source(other, angle, projection, shift),
            ],
        )
        for k, chip, offset, thumb in [
            ("skin-facing", src, (0, 0), front["thumb"]),
            ("skin-turned", target, shift, other["thumb"]),
            ("skin-repeat", copy, stats["sameResampled"]["offset"], front["thumb"]),
        ]:
            frames[k][angle] = dict(
                images=stored(cache, chip, offset),
                thumb=thumb,
                box=[0, 0, 2 * (HALF - TRIM), 2 * (HALF - TRIM)],
            )
    catalog = {}
    for role, tiles in frames.items():
        patch = dict(
            name=name,
            kind="face",
            role=role,
            views=list(SIDES),
            frames=tiles,
            inputs=row["inputs"],
            stats={},
            patch=dict(head=stamp, scores=scores, trim=TRIM),
            size=row["size"],
        )
        code = cache.blob(encode(patch), "json").split(".")[0]
        labels = {
            "skin-facing": "Cheek · front",
            "skin-turned": "Cheek · oblique",
            "skin-repeat": "Cheek · resampled control",
        }
        catalog[role] = dict(
            key=code, title=labels[role], views=list(SIDES), kind="face", source=stamp
        )
    with updating(REVIEW / "catalog.json") as d:
        if d[name]["head"]["key"] != stamp:
            raise ValueError("Changed head")
        d[name].update(catalog)
    return dict(
        head=stamp, keys={k: v["key"] for k, v in catalog.items()}, scores=scores
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="+", choices=DEVELOPMENT + TEST)
    print(json.dumps({n: evaluate(n) for n in cli.parse_args().names}, indent=2))
