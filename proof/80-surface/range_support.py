"""Source-only compatibility of registered first hits, including occlusion.

A point from A may be hidden in B. It cannot be *in front* of B's first hit
or in B's background. Treat each receiving pixel as a square with the
recorded depth interval. For each small part of the sender's allowed ray
segment, bound its projections by rectangles and test against the most
permissive square in each rectangle. An empty intersection rules out the
measurement under these assumptions. A non-empty one is inconclusive.

Apertures are chosen exclusively on the reference. These diagnostics never
modify sensor masks, pixel scores, fitting weights or stored calibration.
"""

from argparse import ArgumentParser
import csv
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from assessment import read, name, CACHE_ROOT
from foreground_trace import select
from local_review import windows
from surface_support import sensor


def envelope(mask, valid, z, tolerance, *, pad=0):
    if (
        mask.shape != valid.shape
        or mask.shape != z.shape
        or z.ndim != 2
        or pad < 0
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("Invalid receiving field")
    bound = np.where(
        mask, np.where(valid & np.isfinite(z), z + tolerance, np.inf), -np.inf
    )
    if pad:
        bound = cv2.dilate(
            np.float64(bound),
            np.ones((2 * pad + 1, 2 * pad + 1), "B"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=float("inf"),
        )
    return bound


def allowed(c, upper, path, *, eps=1.0e-6):
    """Conservative acceptance per subinterval, without raster re-sampling.

    Projection of a straight segment is monotone in each screen axis in
    front of the pinhole. Camera range is affine along the sender's ray.
    Out of frame or beyond the camera centre means no constraint.
    """
    if (
        path.ndim != 3
        or path.shape[-1] != 3
        or path.shape[1] < 2
        or upper.ndim != 2
        or eps < 0
        or not np.isfinite(path).all()
    ):
        raise ValueError("Invalid ray interval")
    h, w = upper.shape
    inv = getattr(c, "inverse_distance", 0.0)
    if inv:
        front = (path - c.origin) @ c.R[2] < 1 / inv
        path = np.where(front[..., None], path, c.origin)
    else:
        front = np.ones(path.shape[:2], bool)
    proj = c.project(path)
    a, b = proj[:, :-1], proj[:, 1:]
    low = np.minimum(a, b)
    high = np.maximum(a, b)
    unknown = (
        (low[..., 0] <= -0.5 + eps)
        | (high[..., 0] >= w - 0.5 - eps)
        | (low[..., 1] <= -0.5 + eps)
        | (high[..., 1] >= h - 0.5 - eps)
        | ~front[:, :-1]
        | ~front[:, 1:]
    )
    lo = np.ceil(np.clip(low[..., :2] - 0.5 - eps, 0, [w - 1, h - 1])).astype(int)
    hi = np.floor(np.clip(high[..., :2] + 0.5 + eps, 0, [w - 1, h - 1])).astype(int)
    extent = hi - lo
    if not extent.size:
        return np.empty(lo.shape[:2], bool)
    # Subdivide more if necessary. Refuse an enormous rectangular stencil.
    nx, ny = np.max(extent, axis=(0, 1)) + 1
    if nx * ny > 4096:
        raise ValueError("Use smaller subintervals")
    okay = unknown.copy()
    for i in range(nx):
        u = np.minimum(lo[..., 0] + i, hi[..., 0])
        for j in range(ny):
            v = np.minimum(lo[..., 1] + j, hi[..., 1])
            okay |= low[..., 2] <= upper[v, u] + eps
    return okay


def segment(c, xy, z, tolerance, *, bins=64):
    if bins < 1 or tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("Invalid range")
    a, b = [
        c.unproject(np.column_stack([xy, z + sign * tolerance])) for sign in (-1, 1)
    ]
    return (
        a[:, None, :] + np.linspace(0, 1, bins + 1)[None, :, None] * (b - a)[:, None, :]
    )


def probes(c, mask, valid, depth, front, span):
    """One stable foreground sample just inside each source step."""
    inset = max(1, int(round(0.012 * span * c.scale)))
    for lab, (left, t, w, h) in windows(c, mask.shape, front, span).items():
        if "-" not in lab or lab.endswith("-whole"):
            continue
        top = lab.endswith("-top")
        r = np.s_[t : t + h, left : left + w]
        flip = -1 if top else 1
        y, x, _ = select(
            mask[r][::flip], valid[r][::flip], depth[r][::flip], c.scale, span
        )
        y = y - inset
        ok = y >= 0
        y, x = y[ok], x[ok]
        y = t + (h - 1 - y if top else y)
        x = left + x
        ok = valid[y, x] & np.isfinite(depth[y, x])
        if ok.any():
            yield lab, np.column_stack([x[ok], y[ok]]), depth[y[ok], x[ok]]


def lower_edge(c, mask, valid, depth, span, start):
    """Samples just above the terminal cut on sensors looking across it.

    A frame boundary is not a silhouette. Select only complete columns and
    use the recipe's existing attachment plane to split the diagnostic.
    """
    if abs(c.R[2, 1]) > 0.5 or c.R[1, 1] < 0.5:
        return
    inset = max(1, int(round(0.012 * span * c.scale)))
    end = mask.shape[0] - 1 - np.argmax(mask[::-1], axis=0)
    x = np.flatnonzero(mask.any(axis=0) & (end < mask.shape[0] - 1) & (end >= inset))
    y = end[x] - inset
    ok = valid[y, x] & mask[y, x] & np.isfinite(depth[y, x])
    for step in range(1, inset + 1):
        ok &= mask[y + step, x]
    x, y = x[ok], y[ok]
    q = np.column_stack([x, y, depth[y, x]])
    p = c.unproject(q)
    below = p[:, 1] < start * span
    if below.any():
        yield "termination", q[below, :2], q[below, 2]


def check(
    person,
    tag,
    views,
    against,
    seed,
    *,
    padding=(0.0, 0.025),
    bins=64,
    termination=None,
    outline_only=False,
):
    root = CACHE_ROOT / "sheets" / name(person) / f"{seed}-clean"
    span = read(root / "registered/cameras.json")["span"]
    folder = root / name(tag) / "sculpt"
    card = read(folder / "card.json")
    front = SimpleNamespace(R=np.array(card["cameras"]["front"]["R"]))
    checks = []
    for view in views:
        c, m, vd, _, z, _, audit = sensor(root, person, card, view, folder)
        tol = audit["rays"]["agreement"]["depth"]["tolerance"]
        groups = (
            probes(c, m, vd, z, front, span)
            if termination is None
            else lower_edge(c, m, vd, z, span, termination)
        )
        for lab, xy, depth in groups:
            path = segment(c, xy, depth, tol, bins=bins)
            checks.append((view, lab, path, audit["source"]))
    for p in padding:
        joint = {}
        for other in against:
            c, m, vd, _, z, _, audit = sensor(root, person, card, other, folder)
            tol = audit["rays"]["agreement"]["depth"]["tolerance"]
            pad = int(np.ceil(p * span * c.scale))
            upper = envelope(
                m, np.zeros_like(vd) if outline_only else vd, z, tol, pad=pad
            )
            for view, lab, path, src in checks:
                if other == view:
                    continue
                ok = allowed(c, upper, path)
                key = view, lab
                if key not in joint:
                    joint[key] = ok.copy()
                else:
                    joint[key] &= ok
                yield dict(
                    case=person,
                    view=view,
                    region=lab,
                    source=src,
                    against=other,
                    padRatio=p,
                    bins=bins,
                    rays=len(ok),
                    incompatible=int((~ok.any(1)).sum()),
                )
        for view, lab, path, src in checks:
            if (view, lab) in joint:
                ok = joint[view, lab]
                yield dict(
                    case=person,
                    view=view,
                    region=lab,
                    source=src,
                    against="all",
                    padRatio=p,
                    bins=bins,
                    rays=len(ok),
                    incompatible=int((~ok.any(1)).sum()),
                )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("case", type=name)
    cli.add_argument("tag", type=name)
    cli.add_argument("--views", type=name, nargs="+", required=True)
    cli.add_argument("--against", type=name, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument("--bins", type=int, default=64)
    cli.add_argument(
        "--termination", type=float, help="Height of attachment plane in spans"
    )
    cli.add_argument(
        "--outline-only",
        action="store_true",
        help="Allow any range inside the receiving silhouette",
    )
    args = cli.parse_args()
    cv2.setNumThreads(1)
    rows = list(
        check(
            args.case,
            args.tag,
            args.views,
            args.against,
            args.seed,
            bins=args.bins,
            termination=args.termination,
            outline_only=args.outline_only,
        )
    )
    if args.termination is not None or args.outline_only:
        for record in rows:
            record.update(termination=args.termination, outlineOnly=args.outline_only)
    if not rows:
        raise ValueError("No compatible observation domains")
    with args.out.open("w") as out:
        report = csv.DictWriter(out, fieldnames=rows[0])
        report.writeheader()
        report.writerows(rows)
    for r in rows:
        if r["against"] == "all":
            print(r["view"], r["region"], r["padRatio"], r["incompatible"], r["rays"])
