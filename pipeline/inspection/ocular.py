"""Visible upper and lower lid motion in fixed reference rays, with a mirror check."""

from dataclasses import dataclass
import numpy as np
import cv2
from orbital import RINGS
from inspection.visibility import dice


@dataclass(frozen=True)
class Eye:
    outline: np.ndarray
    raw: np.ndarray
    pupil: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    span: float
    closed: bool


def contour(plane, marks, side):
    top, bot, center = RINGS[side]
    pts = plane.uv(marks)
    u = pts[top]
    d = pts[bot]
    if (
        not np.isfinite(np.r_[u, d, pts[center, None]]).all()
        or np.any(np.r_[u, d] < 1.0)
        or np.any(np.r_[u, d] >= np.array(plane.size) - 1)
    ):
        raise ValueError("Truncated eye")
    length = np.linalg.norm(u[0] - u[-1]) * plane.step
    if not 8.0 < length < 46.0:
        raise ValueError("Check canthi")
    # Keep contradictory points as evidence of detector uncertainty. A closed
    # eyelid can still have a thin polygon due to landmark separation.
    axis = (u[-1] - u[0]) * plane.step / length
    delta = (
        (d[1:-1] - u[1:-1])
        @ np.array([-axis[1], axis[0]])
        * np.sign(axis[0])
        * plane.step
    )
    outline = np.r_[u, d[::-1]]
    a = np.zeros(plane.size[::-1], dtype="B")
    cv2.fillPoly(a, [np.rint(outline * 16.0).astype("i")], 1, shift=4)
    return Eye(
        outline,
        a.astype(bool),
        pts[center],
        u,
        d,
        float(np.max(delta)),
        bool(np.max(delta) < 1.55),
    )


def tracks(a, b, step):
    return dict(
        corners=float(
            np.linalg.norm(a.upper[[0, -1]] - b.upper[[0, -1]], axis=1).max() * step
        ),
        aperture=float(abs(a.span - b.span)),
        pupil=float(np.linalg.norm(a.pupil - b.pupil) * step),
        agreement=float(dice(a.raw, b.raw)),
    )


def height(mask):
    return mask.sum(axis=0).max()


def margins(mask, cols):
    seen = mask[:, cols]
    valid = seen.sum(0) >= 2
    low = len(mask) - 1 - seen[::-1].argmax(0)
    high = seen.argmax(0)
    return np.stack([high, low], 1), valid


def analyze(reference, mesh, step, uncertainty):
    """Report movement independent of rest error and retain the absolute error too.

    Reference lists two readings per time, first rest then action. Mesh
    contains visible globe pixels, exposed lining pixels and projected pupil.
    """
    if (
        len(reference) != 2
        or len(mesh) != 2
        or not (0.0 < step < 2 and uncertainty >= 0.0)
    ):
        raise ValueError("Check action and scale")
    if (
        len(
            {v.shape for v, _, _ in mesh}
            | {e.raw.shape for pair in reference for e in pair}
        )
        != 1
    ):
        raise ValueError("Different camera crops")
    agreement = [tracks(a, b, step) for a, b in reference]
    ok = True
    for (a, b), m in zip(reference, agreement):
        if (
            a.closed != b.closed
            or m["corners"] > 2.4
            or m["aperture"] > 1.8
            or (not a.closed and m["agreement"] < 0.69)
        ):
            ok = False
    a, b = [p[0] for p in reference]
    before, after = mesh
    base, out = before[0], after[0]
    if a.closed:
        ok = False
    support = (
        min(m["agreement"] for m in agreement if m["agreement"] >= 0.0)
        if not b.closed
        else agreement[0]["agreement"]
    )
    coverage = max(0.0, min(1.0, support)) if ok else 0.0
    meta = dict(coverage=coverage, reference_closed=b.closed, agreement=agreement)

    def measured(
        key, obs, actual, unit, warning, tolerance, *, confidence=True, details=None
    ):
        value = float(np.linalg.norm(np.asarray(obs) - actual))
        ready = ok and confidence
        state = (
            "failed"
            if value > warning
            else "inspect" if value > 0.62 * warning else "close"
        )
        status = state if ready else "weak"
        return dict(
            channel=key,
            unit=unit,
            status=status,
            error=value if ready else None,
            tolerance=tolerance,
            coverage=coverage if ready else 0.0,
            details=dict(
                observed=np.asarray(obs).tolist(),
                mesh=np.asarray(actual).tolist(),
                **(details or {})
            ),
        )

    rows = []
    for j, (estimate, (mask, lining, pupil)) in enumerate(zip((a, b), mesh)):
        prefix = "neutral" if j == 0 else "posed"
        visible = float(mask.sum() * step**2)
        source = 0.0 if estimate.closed else float(estimate.raw.sum() * step**2)
        exposed = float(lining.sum() * step**2)
        meta[prefix] = dict(visible=visible, expected=source, lining=exposed)
        # A visible conjunctiva is not sclera. Report separately. In
        # obliques the tear duct contributes to the observed aperture.
        rows.append(
            measured(
                prefix + "_opening",
                source,
                visible,
                "mm²",
                max(0.16 * source, 7.0) if source else 0.12,
                3.0 if source else 0.08,
                details={"lining": exposed},
            )
        )
        if not estimate.closed:
            rows.append(
                measured(
                    prefix + "_overlap",
                    1.0,
                    dice(estimate.raw, mask),
                    "1−Dice",
                    0.18,
                    0.03,
                )
            )
            rows.append(
                measured(
                    prefix + "_height",
                    height(estimate.raw) * step,
                    height(mask) * step,
                    "mm",
                    1.3,
                    0.28,
                )
            )
            gaze = (np.asarray(pupil) - estimate.pupil) * step
            rows.append(
                measured(
                    prefix + "_pupil",
                    np.zeros(2),
                    gaze,
                    "mm",
                    1.55,
                    0.32,
                    confidence=agreement[j]["pupil"] < 1.6,
                )
            )
    observed = 0.0 if b.closed else height(b.raw) * step
    rows.append(
        measured(
            "closure",
            float(height(a.raw) * step - observed),
            float((int(height(base)) - int(height(out))) * step),
            "mm",
            1.0,
            0.28,
        )
    )
    # Compare upper and lower margins over a common interval, independent of
    # the rest aperture. Never match different columns just to improve a fit.
    if not b.closed:
        col = np.flatnonzero(a.raw.any(0) & b.raw.any(0))
        data = [margins(v, col) for v in (a.raw, b.raw, base, out)]
        valid = np.logical_and.reduce([k for _, k in data])
        quality = valid.sum() >= max(12, 0.55 * len(col))
        u, v, w, x = [bounds[valid] for bounds, _ in data]
        for j, k in enumerate(("upper_lift", "lower_lift")):
            if valid.any():
                obs = (u[:, j] - v[:, j]) * step
                model = (w[:, j] - x[:, j]) * step
            else:
                obs = model = np.zeros(1)
            rec = measured(
                k,
                float(np.median(obs)),
                float(np.median(model)),
                "mm",
                max(0.95, 1.3 * uncertainty),
                0.28,
                confidence=quality,
                details=dict(
                    columns=int(valid.sum()),
                    expected_columns=len(col),
                    p90=float(np.percentile(abs(obs - model), 90)),
                ),
            )
            if quality and ok:
                e = float(np.median(abs(obs - model)))
                rec.update(
                    error=e,
                    status=(
                        "failed"
                        if e > max(0.95, 1.3 * uncertainty)
                        else "close" if e < 0.55 else "inspect"
                    ),
                )
            rows.append(rec)
        rows.append(
            measured(
                "pupil_shift",
                (b.pupil - a.pupil) * step,
                (np.asarray(after[2]) - before[2]) * step,
                "mm",
                max(1.05, 1.3 * uncertainty),
                0.35,
                confidence=max(x["pupil"] for x in agreement) < 1.6,
            )
        )
    return rows, meta
