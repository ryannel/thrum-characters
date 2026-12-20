"""Trace foreground edges on the unchanged native grid through merge history.

Select one strong range drop per reference column, including transitions
to background. Measure the signed distance from the observed foreground
to its termination in the rendering at the same range split. The windows
are diagnostic only. No local alignment or matching by anatomy is used.
"""

from argparse import ArgumentParser
import csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from assessment import read, sha, name, require, CACHE_ROOT
from surface_support import sensor
from local_review import windows
from clay.neutral_export import read as load
from depth.section import raster_camera


def select(domain, valid, z, scale, span, *, gap=0.2, reach=0.023):
    """Near / far banks must be valid across a physical interval.

    When the far bank is sky, only foreground membership matters. A gap
    in the depth samples inside the object is never interpreted as sky.
    The chosen y is the final centre on the near side of the change.
    """
    if (
        domain.shape != valid.shape
        or domain.shape != z.shape
        or min(scale, span, gap, reach) <= 0
    ):
        raise ValueError("Invalid edge input")
    radius = max(1, int(round(scale * span * reach)))
    inside = domain & valid & np.isfinite(z)

    def sums(values):
        cum = np.cumsum(values, axis=0, dtype="d")
        cum[radius:] -= cum[:-radius]
        return cum[radius - 1 :]

    count = sums(inside)
    foreground = count[:-radius] == radius
    bg = sums(domain)[radius:] == 0
    pair = foreground & ((count[radius:] == radius) | bg)
    mean = sums(np.where(inside, z, 0.0)) / radius
    near = mean[:-radius]
    far = mean[radius:]
    strength = np.where(bg, gap * span, near - far)
    pairing = pair & (strength >= gap * span)
    x = np.flatnonzero(pairing.any(axis=0))
    if not len(x):
        return np.empty(0, int), x, np.empty(0)
    k = np.argmax(np.where(pairing[:, x], strength[:, x], -np.inf), axis=0)
    y = k + radius - 1
    split = np.where(bg[k, x], -np.inf, (near[k, x] + far[k, x]) / 2)
    # A smeared transition can peak on either side of the half step.
    # Measure both the source and candidate relative to the same split.
    d = offsets(y, x, split, inside, z, radius)
    good = np.isfinite(d)
    return y[good] + d[good].astype(int), x[good], split[good]


def offsets(y, x, split, mask, d, radius):
    """Nearest change from near to far, or NaN if entirely missing."""
    step = np.arange(-radius, radius + 2)
    row = y[:, None] + step
    valid = (row >= 0) & (row < mask.shape[0])
    at = np.clip(row, 0, mask.shape[0] - 1), x[:, None]
    inside = mask[at] & (d[at] >= split[:, None])
    falls = inside[:, :-1] & ~inside[:, 1:] & valid[:, :-1] & valid[:, 1:]
    cost = np.where(falls, abs(step[:-1]), np.inf)
    return np.where(falls.any(axis=1), step[np.argmin(cost, axis=1)], np.nan)


def compare(probes, mask, d, scale, span):
    y, x, split = probes
    delta = (
        offsets(y, x, split, mask, d, max(1, int(round(0.37 * span * scale)))) / scale
    )
    finite = np.isfinite(delta)

    def quantile(p):
        return float(np.percentile(delta[finite], p)) if finite.any() else None

    return dict(
        columns=len(y),
        silhouette=int(np.isneginf(split).sum()),
        absent=int((~finite).sum()),
        short=int((delta < 0).sum()),
        long=int((delta > 0).sum()),
        p10=quantile(10),
        median=quantile(50),
        p90=quantile(90),
        lostPixels=int(round(-np.minimum(0, delta[finite]).sum() * scale)),
        addedPixels=int(round(np.maximum(0, delta[finite]).sum() * scale)),
    )


def stage(case, tags, views, seed=137):
    root = CACHE_ROOT / "sheets" / name(case) / f"{seed}-clean"
    span = read(root / "registered/cameras.json")["span"]
    folder = root / name(tags[0]) / "sculpt"
    base = read(folder / "card.json")
    front = SimpleNamespace(R=np.array(base["cameras"]["front"]["R"]))
    frames = {}
    for tag in tags:
        where = root / name(tag) / "sculpt"
        card = read(where / "card.json")
        require(
            all(
                card[k] == base[k]
                for k in ("sheet", "cameras", "range", "exteriorOnly")
            ),
            "Changed frame",
        )
        path = where / "head.glb"
        require(
            card["neutralGlb"]["viewerMesh"] == card["key"]
            and sha(path) == card["neutralGlb"]["sha256"],
            "Mismatched surface",
        )
        frames[tag] = path, card
    for view in views:
        c, m, vd, vn, z, rgb, audit = sensor(root, case, base, view, folder)
        boxes = windows(c, m.shape, front, span)
        roi = {}
        for label, (x, y, w, h) in boxes.items():
            if label.endswith("-whole") or label == "all":
                continue
            reverse = -1 if label.endswith("-top") else 1
            r = np.s_[y : y + h, x : x + w]
            roi[label] = (
                r,
                reverse,
                select(
                    m[r][::reverse], vd[r][::reverse], z[r][::reverse], c.scale, span
                ),
            )
        for tag, (path, card) in frames.items():
            v, t, _ = load(path)
            face, _, d = raster_camera(
                c,
                np.float32(c.project(v)),
                t,
                *m.shape[::-1],
                exterior_only=card["exteriorOnly"],
            )
            seen = (face >= 0) & (face < card["baseDisk"]["triangles"])
            for lab, (r, rev, probe) in roi.items():
                stats = compare(probe, seen[r][::rev], d[r][::rev], c.scale, span)
                valid = vd[r] & seen[r]
                dz = d[r] - z[r]
                result = dict(
                    person=case,
                    view=view,
                    tag=tag,
                    export=card["key"],
                    region=lab,
                    source=audit["source"],
                    scale=c.scale,
                    span=span,
                    **stats,
                    ref=int(vd[r].sum()),
                    missed=int((vd[r] & ~seen[r]).sum()),
                    outside=int((~m[r] & seen[r]).sum()),
                    tooFar=int((valid & (dz < -0.2 * span)).sum()),
                    tooNear=int((valid & (dz > 0.2 * span)).sum()),
                )
                print(
                    view,
                    lab,
                    tag,
                    *(
                        round(stats[k], 2) if stats[k] is not None else "-"
                        for k in ("columns", "absent", "p10", "median", "p90")
                    ),
                    result["missed"],
                    result["tooFar"],
                    flush=True,
                )
                yield result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("case", type=name)
    cli.add_argument("tags", type=name, nargs="+")
    cli.add_argument("--views", type=name, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=137)
    a = cli.parse_args()
    rows = list(stage(a.case, a.tags, a.views, a.seed))
    with a.out.open("w") as out:
        report = csv.DictWriter(out, fieldnames=rows[0])
        report.writeheader()
        report.writerows(rows)
