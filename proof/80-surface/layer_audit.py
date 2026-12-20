"""Audit one-sided silhouette matches on fixed native pixel centres.

A rear surface can project outside the outline of a nearer one. A binary
silhouette can then improve merely by fattening the front surface. Keep
the original rays as the denominator, split out far pixels with a resolved
step immediately inside the rim, and count nearer-data substitutions and
missing geometry separately. No fitted points participate in selection.
"""

from argparse import ArgumentParser
import csv
from pathlib import Path
import numpy as np
from assessment import read, require, sha, name, CACHE_ROOT
from surface_support import sensor
from clay.neutral_export import read as read_glb
from depth.section import raster_camera


def classify(domain, valid, z, size, span, *, reach=0.24, gap=0.32, inset=0.008):
    """Estimate depth order on short uninterrupted runs from every border."""
    if (
        z.shape != valid.shape
        or domain.shape != z.shape
        or min(size, span, gap, inset, reach) <= 0
    ):
        raise ValueError("Invalid native inputs")
    half = np.full(z.shape, np.inf, "f")
    near = np.zeros(z.shape, bool)
    for axis in (0, 1):
        for direction in (1, -1):

            def turn(a):
                return np.swapaxes(a, 0, axis)[:, ::direction]

            m, v, d, h, n = map(turn, (domain, valid, z, half, near))
            y = np.flatnonzero(m.any(1))
            radius = max(2, int(round(inset * size)))
            steps = min(m.shape[1], int(round(reach * size)))
            if steps < 4 * radius + 1 or not len(y):
                continue
            index = m[y].argmax(1)[:, None] + np.arange(steps)
            inside = index < m.shape[1]
            index = np.minimum(m.shape[1] - 1, index)
            r = y[:, None], index
            support = np.logical_and.accumulate(inside & m[r], axis=1)
            ok = v[r] & support & np.isfinite(d[r])
            data = np.where(ok, d[r], 0.0)

            def mean(a):
                # Full windows on both sides. A one-pixel palette glitch
                # or a gap cannot create a step.
                total = np.pad(np.cumsum(a, axis=1, dtype=float), ((0, 0), (1, 0)))
                return (total[:, radius:] - total[:, :-radius]) / radius

            a = mean(data)
            full = mean(ok) == 1.0
            delta = a[:, radius:] - a[:, :-radius]
            fine = full[:, radius:] & full[:, :-radius]
            threshold = gap * span
            # Even an arbitrarily large one-pixel error cannot count as a
            # second layer. The two samples nearest each side must agree.
            near_end = data[:, radius : steps - radius + 1]
            near_next = data[:, radius + 1 : steps - radius + 2]
            far_end = data[:, radius - 1 : steps - radius]
            far_prev = data[:, radius - 2 : steps - radius - 1]
            supported = (
                np.minimum(near_end, near_next) - np.maximum(far_end, far_prev)
            ) >= threshold
            choice = np.where(fine & supported & (delta >= threshold), delta, 0.0)
            j = np.argmax(choice, axis=1)
            l = np.arange(len(y))
            strong = (choice[l, j] > 0) & (j >= radius)
            boundary = j + radius
            # The far interval must actually belong to the same layer.
            limit = (a[l, j] + a[l, boundary]) * 0.5
            width = np.arange(steps) - boundary[:, None]
            observed = ok & strong[:, None]
            far = observed & (width < 0) & (data < limit[:, None])
            yy, xx = np.nonzero(far)
            rr = y[yy], index[yy, xx]
            h[rr] = np.minimum(h[rr], limit[yy])
            fg = observed & (width >= 0) & (width < radius) & (data >= limit[:, None])
            yy, xx = np.nonzero(fg)
            n[y[yy], index[yy, xx]] = True
    return np.isfinite(half), half, near


def agreement(d, hit, far, half, near):
    incompatible = far & hit & (d >= half)
    absent = far & ~hit
    represented = far & hit & ~incompatible
    return dict(
        far=int(far.sum()),
        missing=int(absent.sum()),
        wrongLayer=int(incompatible.sum()),
        behind=int(represented.sum()),
        inner=int(near.sum()),
        innerMissing=int((near & ~hit).sum()),
    )


def measure(person, tags, views=None, *, seed=137):
    root = CACHE_ROOT / "sheets" / name(person) / f"{seed}-clean"
    span = read(root / "registered/cameras.json")["span"]
    surfaces = []
    for tag in tags:
        dest = root / name(tag) / "sculpt"
        card = read(dest / "card.json")
        if not surfaces:
            first, base = card, dest
        require(
            all(
                card[k] == first[k]
                for k in ("sheet", "range", "cameras", "calibration")
            ),
            "Different sensor",
        )
        require(
            card["neutralGlb"]["viewerMesh"] == card["key"]
            and card["exteriorOnly"]
            and card["neutralGlb"]["sha256"] == sha(dest / "head.glb"),
            "Different exported surface",
        )
        v, t, _ = read_glb(dest / "head.glb")
        surfaces.append((tag, card["key"], v, t))
    for k in views or first["used"]:
        c, domain, vd, vn, z, rgb, audit = sensor(root, person, first, k, base)
        selected = classify(domain, vd, z, c.scale * span, span)
        for tag, key, v, t in surfaces:
            hit, _, d = raster_camera(
                c, np.float32(c.project(v)), t, *z.shape[::-1], exterior_only=True
            )
            data = agreement(d, hit >= 0, *selected)
            print(person, k, tag, *data.values(), flush=True)
            yield dict(
                person=person,
                view=k,
                tag=tag,
                export=key,
                source=audit["source"],
                **data,
            )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("person", type=name)
    cli.add_argument("tags", nargs="+", type=name)
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument("--views", type=name, nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    arg = cli.parse_args()
    with arg.out.open("w") as stream:
        writer = None
        for row in measure(arg.person, arg.tags, arg.views, seed=arg.seed):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
