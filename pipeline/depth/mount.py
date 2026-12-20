"""Refine rigid stereo cameras where both measurements meet a straight sensor cut.

An image end with no view of the other side is not evidence that the object
ends in that plane. Use it as a soft bound on physically plausible travel.
Neighbouring directions provide additional epipolar constraints. Do not
sample a new reference image or change the positions of measured pixels.
"""

from base import unit
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .optics import support
from .section import Portrait
from .contacts import grids
from .lenses import along, reachable
import numpy as np
from raster import sample
import cv2
from .lenses import sample_grid
from .turn import inverse


def patchpairs(p, z, *, stride=5, size=0.115, density=0.08, reach=0.125):
    f, c = p.f, p.c

    def blur(a):
        return cv2.GaussianBlur(np.float32(a), (0, 0), stride * 0.46)

    ni = unit(blur(p.oa.normal)) @ np.float32(f.R @ c.R.T)
    nb = unit(blur(p.ob.normal))
    rr = max(1, round(p.span * p.c.scale * size / stride))
    r = max(1, round(p.span * p.c.scale * reach / stride))
    dd = max(1, round(p.span * p.c.scale * density / stride))
    y, x, uv, vel = sample_grid(p, z, stride=stride, mask=p.bgrid)
    guess = unit(sample(ni, uv[:, :2]))
    change = np.abs(sample(inverse(f, c, z, p.bgrid, p.sa), uv[:, :2]) - uv[:, 2])
    remap = np.zeros_like(nb[::stride, ::stride])
    target = nb[::stride, ::stride].copy()
    possible = (change < 1.0) & (guess[:, 2] > 0.05)
    remap[y // stride, x // stride] = guess * possible[:, None]
    pairs = []
    for j in range(rr + r, target.shape[0] - rr - r, dd):
        for i in range(rr + r, target.shape[1] - rr - r, dd):
            s = np.s_[j - rr : j + rr + 1, i - rr : i + rr + 1]
            patch = target[s]
            if np.mean((patch @ np.float32(c.R @ f.R[2])) > 0.0) < 0.70:
                continue
            if np.mean(np.sum(patch**2, axis=2)) < 0.96:
                continue
            texture = np.sqrt(np.sum(np.var(patch, axis=(0, 1))))
            if texture < 0.145:
                continue
            u = r + rr
            against = remap[j - u : j + u + 1, i - u : i + u + 1]
            val = cv2.matchTemplate(against, patch, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (ix, iy) = cv2.minMaxLoc(val)
            if peak < 0.5 or min(ix, iy, 2 * r - ix, 2 * r - iy) == 0:
                continue
            ix0 = i + ix - r
            iy0 = j + iy - r
            back = remap[iy0 - rr : iy0 + rr + 1, ix0 - rr : ix0 + rr + 1]
            seen = np.sum(back**2, axis=2) > 0.5
            if seen.mean() < 0.78:
                continue
            pix = np.array([ix0, iy0]) * stride
            xy = p.f.project(p.c.unproject(np.r_[pix, z[pix[1], pix[0]]]))
            pairs.append(
                [
                    *xy[:2],
                    i * stride,
                    j * stride,
                    peak,
                    texture,
                    (ix - r) * stride,
                    (iy - r) * stride,
                    xy[2],
                ]
            )
    return np.asarray(pairs).reshape(-1, 9)


def is_cut(mask, step):
    """Only apply a crop constraint to a long, flat lower boundary."""
    if not mask.any():
        return False
    last = np.nonzero(mask.any(axis=1))[0][-1]
    if last < step:
        return False
    width = mask.sum(axis=1)
    return bool(width[last] >= 0.25 * width.max() and width[last] >= 0.7 * width[last - step])


def _fit_crop(cameras, terms, residual, limits, point_a, point_b, b0, count, span, scale):
    """Allow a real straight cut to end at different heights on the two sensors.

    The first view remains authoritative for all its pixels, so the incoming
    image can end early but cannot require new volume visible in the first.
    Bound the change at a grid of 3D points as well as in angle and pixels.
    """
    from scipy.optimize import minimize

    x0, lo, hi = limits
    hi[6:8] = 0.097
    x = x0.copy()
    x[6:8] = (0.04, 0.015)
    x[8:] = 0.0
    size = np.array([2.0, 2.0, 0.01, 1.0, 10.0, 10.0, 0.02, 0.02, 0.5, 0.5, 0.5, 0.5])
    width = span * scale

    def objective(u):
        a = residual(x0 + u * size)
        return np.sum(2 * (np.hypot(2.0, a) - 2.0)) * 0.004

    def feasible(u):
        params = x0 + u * size
        t, _, edges, _, _ = terms(params)
        f1, c1 = cameras(params)
        rot = Rotation.from_matrix(c1.R @ b0.R.T).as_rotvec(degrees=True)
        a = c1.project(f1.unproject(point_a))[:, 2] - point_b[:, 2]
        b = f1.project(c1.unproject(point_b))[:, 2] - point_a[:, 2]
        jump = np.r_[a, b]
        return (
            0.1
            * np.r_[
                0.075 - t[0],
                0.075 + t[0],
                0.075 - t[1] + 0.006 * width,
                0.075 + t[1],
                0.045 * width - edges[:count],
                0.28 - edges[count:],
                3.0 - rot,
                3.0 + rot,
                0.18 * span - jump,
                0.18 * span + jump,
            ]
        )

    fit = minimize(
        objective,
        (x - x0) / size,
        bounds=list(zip((lo - x0) / size, (hi - x0) / size, strict=True)),
        constraints=dict(type="ineq", fun=feasible),
        method="SLSQP",
        options=dict(maxiter=70, ftol=1.0e-6, eps=1.0e-5),
    )
    if not np.all(np.isfinite(fit.x)) or feasible(fit.x).min() < -1.0e-5:
        return None
    return x0 + fit.x * size


def constrained_pose(
    p,
    base,
    correction,
    *,
    cropped=False,
    weight=10.0,
    regular=0.015,
    clip=0.15,
    drift=3.0,
    focus=3.0,
    extra=3.0,
    cross=0.15,
    flat=0.75,
    ratio=0.03,
    angular=3.0,
):
    """Minimum change of the complete optical model satisfying aperture clipping."""
    if cropped:
        cross, angular, focus, regular = 0.06, 3.0, 0.65, 0.015
        extra, weight, drift, ratio, flat = 6.0, 0.15, 3.0, 1.0, 0.5
    x0 = np.array(base["params"])
    a0 = Portrait(**base["first"])
    b0 = Portrait(**base["second"])
    w, h = np.array(p.mask.shape[::-1]) - 1
    w1, h1 = np.array(p.bgrid.shape[::-1]) - 1
    f, c = p.registered

    def cameras(param):
        alpha, beta, ratio, yaw, tx, ty, ka, kb = param[:8]
        if cropped:
            ka, kb = max(0.0, ka), max(0.0, kb)
        r = Rotation.from_euler("ZYZ", [-beta, -yaw, alpha], degrees=True).as_matrix() @ f.R
        fc = np.array([w, h]) * 0.5 * (1 + param[8:10])
        bc = np.array([w1, h1]) * 0.5 * (1 + param[10:])
        first = Portrait(f.R, f.scale, f.offset, fc, ka / p.span)
        off = c.offset[2] + (c.R[2] - r[2]) @ [0, 0, -p.span]
        return first, Portrait(r, f.scale * ratio, [tx, ty, off], bc, kb / p.span)

    A, B = support(p.grid), support(p.bgrid)
    ma, mb = p.a[p.ids], p.b[p.ids]
    # Choose uniformly spaced first and second edge sites.
    # Stay four image samples inside the cut, beyond the extrapolated support ring.
    step = 4
    cuts = []
    for mask, field in [
        (p.grid, grids(p, p.q if cropped else p.original)),
        (p.bgrid, p.incoming["z"]),
    ]:
        y, x = np.nonzero(mask)
        last = y.max()
        xx = x[y == last]
        if not is_cut(mask, step):
            return base
        ids = np.linspace(0, len(xx) - 1, 28).astype(int)
        dd = field[last - step, xx[ids]]
        cuts.append(np.c_[xx[ids], np.repeat(float(last), len(ids)), dd])
    a, b = cuts
    # Hold the common support tight and regularise by camera reprojection in a uniform volume
    grid = np.stack(
        np.meshgrid(
            np.linspace(-0.9, 0.9, 5), np.linspace(-1.1, 1.1, 5), np.linspace(-1.5, 0.4, 4)
        ),
        axis=-1,
    ).reshape(-1, 3)
    v = a0.unproject(np.r_[f.offset[:2], f.offset[2]]) + p.span * grid @ a0.R
    ua, ub = a0.project(v), b0.project(v)

    def terms(param):
        f1, c1 = cameras(param)
        height = along(f1, c1)
        err = lambda x, y: (height(f1, x) - height(c1, y)) * c1.scale
        tang = (
            np.array(
                [
                    np.min(height(f1, A)) - np.min(height(c1, B)),
                    np.max(height(f1, A)) - np.max(height(c1, B)),
                ]
            )
            * c1.scale
        )
        adv = c1.project(f1.unproject(a))[:, 1] - b[0, 1]
        rec = f1.project(c1.unproject(b))[:, 1] - a[0, 1]
        shift = np.r_[(f1.project(v) - ua)[:, :2].ravel(), (c1.project(v) - ub)[:, :2].ravel()]
        move = np.r_[c1.project(f1.unproject(ua)) - ub, f1.project(c1.unproject(ub)) - ua]
        err2 = np.c_[move[:, 0], move[:, 2] * (5.0 if cropped else 4.0)] * cross
        adv = (
            adv
            - abs(
                c1.project(f1.unproject(a + [0, 0, 0.1 * p.span]))[:, 1]
                - a[0, 1]
                - (adv + b[0, 1] - a[0, 1])
            )
            * flat
        )
        links = err(correction[:, :2], correction[:, 2:4]) * correction[:, 4] * extra
        if cropped:
            links = np.r_[links, np.maximum(adv, 0.0) * weight, np.maximum(rec, 0.0) * weight]
        return (
            tang,
            err(ma, mb),
            np.r_[adv, ratio * rec],
            shift,
            np.r_[links, err2.ravel(), (c1.R - b0.R).ravel() * 60.0 * angular],
        )

    def residual(param):
        t, sites, edges, projected, links = terms(param)
        return np.r_[
            t * pressure,
            sites * drift,
            np.maximum(edges - clip, 0.0) * strength,
            projected * regular,
            links,
            (param - x0)
            / np.array([1.0, 1.0, 0.006, 0.25, 8.0, 8.0, 0.01, 0.01, 0.3, 0.3, 0.3, 0.3])
            * focus,
        ]

    x = x0.copy()
    lo = np.r_[-25.0, -25.0, x0[2] * 0.94, x0[3] - 2, x0[4:6] - 100, 0.0, 0.0, [-1.0] * 4]
    hi = np.r_[25.0, 25.0, x0[2] * 1.06, x0[3] + 2, x0[4:6] + 100, 0.11, 0.11, [1.0] * 4]
    passes = [(weight, 2.0), (weight, 40.0), (weight, 2000.0)]
    if cropped:
        strength, pressure = 0.0, 0.0
        x = _fit_crop(cameras, terms, residual, (x0, lo, hi), ua, ub, b0, len(a), p.span, p.c.scale)
        if x is None:
            return base
        passes = []
    for strength, pressure in passes:
        fit = least_squares(
            residual, x, bounds=(lo, hi), x_scale="jac", loss="soft_l1", f_scale=3.0, max_nfev=100
        )
        x = fit.x
        if np.max(abs(terms(x)[0])) < 0.18 and np.max(terms(x)[2][: len(a)]) < 0.5:
            break
    nf, nc = cameras(x)
    t, marks, edges, change, links = terms(x)
    print(
        "pose",
        np.round(x, 4).tolist(),
        "anchor",
        round(abs(marks).mean(), 1),
        "support",
        t.round(2),
        "edges",
        np.percentile(edges, [0, 50, 100]).round(2),
        "change",
        np.percentile(abs(change), [50, 95]).round(2),
    )
    row = dict(
        first=nf.record(),
        second=nc.record(),
        params=x,
        support=t,
        markers=marks,
        initial=base,
        links=len(correction),
        cutExcess=edges,
        change95=float(np.percentile(abs(change), 95)),
    )
    return row if cropped or reachable(row) else base


def _weighted_matches(p, m):
    a, b = m[:, :2], m[:, 2:4]
    # Avoid counting many similar patches in one small area as independent votes.
    cells = np.floor(a / (p.f.scale * p.span * 0.32))
    ix, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)[1:]
    weights = (
        np.clip((m[:, 4] - 0.32) / 0.43, 0.2, 1.0)
        * np.clip(m[:, 5] / 0.38, 0.3, 1.0)
        / np.sqrt(count[ix])
    )
    # Give parallax a vote even when a textured plane dominates the image.
    median = np.median(m[:, 8])
    weights *= np.clip(abs(m[:, 8] - median) / (p.span * 0.7), 0.45, 3.0)
    return np.c_[a, b, weights], cells.astype(int)


def refine_mount(p, base, z):
    if not all(is_cut(mask, 4) for mask in (p.grid, p.bgrid)):
        return base
    m = np.vstack([patchpairs(p, z), patchpairs(p, z, size=0.065, reach=0.10, density=0.055)])
    if len(m) < 12:
        return base
    return constrained_pose(p, base, _weighted_matches(p, m)[0])


def _residuals(row, matches):
    f, c = Portrait(**row["first"]), Portrait(**row["second"])
    height = along(f, c)
    residual = (height(f, matches[:, :2]) - height(c, matches[:, 2:4])) * c.scale
    return abs(residual)


def compare_crops(p, base, z):
    """Accept an early second cut only if independent regions agree.

    Partition matched patches by location, keeping every patch on a given
    block together. Fit without one group at a time. The final candidate
    must improve withheld parallax-weighted reprojection and the original
    anchor error. Keep both camera records, including on rejection.
    """
    if not all(is_cut(mask, 4) for mask in (p.grid, p.bgrid)):
        return base, None
    m = np.vstack(
        [
            patchpairs(p, z, size=a, reach=0.15, density=b, stride=c)
            for a, b, c in ((0.115, 0.08, 5), (0.065, 0.055, 4), (0.05, 0.05, 4))
        ]
    )
    if len(m) < 12:
        return base, None
    matches, cells = _weighted_matches(p, m)
    group = (cells[:, 0] + 3 * cells[:, 1]) % 5
    old = _residuals(base, matches)
    unseen = np.zeros_like(old)
    weight = matches[:, 4] ** 2
    checks = []
    for i in range(5):
        reserve = group == i
        if not reserve.any() or (~reserve).sum() < 12:
            return base, None
        row = constrained_pose(p, base, _weighted_matches(p, m[~reserve])[0], cropped=True)
        unseen[reserve] = _residuals(row, matches[reserve])
        checks.append(
            dict(
                n=int(reserve.sum()),
                before=np.average(old[reserve], weights=weight[reserve]),
                after=np.average(unseen[reserve], weights=weight[reserve]),
            )
        )
    row = constrained_pose(p, base, matches, cropped=True)
    before = np.average(old, weights=weight)
    after = np.average(unseen, weights=weight)
    anchor0 = np.mean(abs(np.asarray(base["markers"])))
    anchor1 = np.mean(abs(np.asarray(row["markers"])))
    accept = bool(after < before and anchor1 <= anchor0 and row is not base)
    decision = dict(
        accepted=accept,
        groups=checks,
        mean=[before, after],
        anchors=[anchor0, anchor1],
        n=len(matches),
        trial=row if row is not base else None,
    )
    print(
        "Cropped camera",
        accept,
        "held out",
        round(before, 2),
        round(after, 2),
        "anchors",
        round(anchor0, 2),
        round(anchor1, 2),
    )
    return (row if accept else base), decision
