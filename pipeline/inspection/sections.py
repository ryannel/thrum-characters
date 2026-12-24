"""Cross-check a changing profile against depth, slope, outline and a rigid control.

All sections follow the image projection of the relevant segment. These are
optical observations on equal fractions along the segment, not a reconstruction
of a hidden anatomical section. Never turn a contour into a circumference.
"""

from dataclasses import dataclass
import numpy as np
from .charts import grid, Grid, sample
from .profiles import trace
from .score import rounded
from .kinetics import length

# Apply the same fraction to the measured and rendered chord, recording
# their widths as a separate observable. Stay clear of tangent views.
PROFILE = np.linspace(-0.68, 0.68, 41)
MID = len(PROFILE) // 2
CHANNELS = ("width", "depth", "slopes", "form")
COLUMNS = ("direct", "mirror", "alternate", "mesh", "rigid")


@dataclass(frozen=True)
class Sections:
    valid: np.ndarray
    pixels: np.ndarray
    width: np.ndarray
    # Signed centre-to-sample depth loss by each of two methods.
    relief: np.ndarray
    cz: np.ndarray
    axial: np.ndarray
    scale: float


def integrate(z, n, width):
    """Integrate dz/dx = -nx/nz from the middle of each visible chord."""
    z, n, w = [np.asarray(a, float) for a in (z, n, width)]
    if (
        z.shape != (len(w), len(PROFILE))
        or w.shape != (len(z),)
        or n.shape != z.shape + (3,)
        or not np.isfinite(z + n.sum(2) + w[:, None]).all()
        or np.any(w <= 0)
    ):
        raise ValueError("Check profiles")
    slope = n[:, :, 0] / np.clip(n[:, :, 2], 0.22, 1.0)
    integral = np.cumsum(
        0.25 * (slope[:, 1:] + slope[:, :-1]) * np.diff(PROFILE) * w[:, None], axis=1
    )
    integral = np.hstack([np.zeros((len(z), 1)), integral])
    return np.stack(
        (z[:, MID : MID + 1] - z, integral - integral[:, MID : MID + 1]), axis=1
    )


def capture(strip, height, joints, scale, mask, field, allowed=None):
    if strip.extent != 0 or len(strip.ids) != 2:
        raise ValueError("Need one straight segment")
    bounds = trace(strip, height, joints, scale, mask, allowed)
    g = grid(strip, joints, scale, height, 2.0)
    ok = np.isfinite(bounds).all(1)
    bounds = np.where(ok[:, None], bounds, 40.0)
    direct = g.pixels[:, -1] - g.pixels[:, 0]
    direct /= length(direct)[:, None]
    centre = g.pixels[:, g.pixels.shape[1] // 2]
    u = centre + direct * scale * (bounds[:, 0] - bounds[:, 1])[:, None] * 0.5
    width = bounds.sum(1)
    pixels = (
        u[:, None, :]
        + 0.5
        * PROFILE[None, :, None]
        * width[:, None, None]
        * direct[:, None, :]
        * scale
    )
    data = sample(field, Grid(pixels, g.basis, g.step), allowed)
    n = data.n
    valid = ok & data.valid.all(1) & (n[..., 2].min(1) > 0.25)
    axial = np.median(n[:, 13:28, 1] / np.maximum(0.22, n[:, 13:28, 2]), axis=1)
    return Sections(
        valid,
        pixels,
        width,
        integrate(data.z, n, width),
        np.median(data.z[:, 15:26], axis=1),
        axial,
        scale,
    )


def turn(s, ids):
    """Endpoint and normal estimates of axial tilt. They coincide on an
    ideal cylinder. Both are approximations on a tapering or twisted limb.
    """
    h = max(1, len(ids) // 4)
    a, b = ids[:h], ids[-h:]
    mid = s.pixels[:, MID]
    separation = length(np.median(mid[b], axis=0) - np.median(mid[a], axis=0)) / s.scale
    if not np.isfinite(separation) or separation < 1.0e-5:
        raise ValueError("Short baseline")
    slope = (np.median(s.cz[b]) - np.median(s.cz[a])) / separation
    return 1.0 / np.hypot(1.0, [slope, np.median(s.axial[ids])])


def sag(profiles):
    """The even component cancels a linear cross-axis tilt."""
    return (profiles[..., 0] + profiles[..., -1]) * 0.5


def compare(pair, pose="usable"):
    """Both states contain three source readings, the mesh and a rigid replay.

    Preserve contradictory observations for diagnosis. Avoid treating the two
    estimators or the flipped photograph as independent evidence.
    """
    if len(pair) != 2 or any(len(row) != len(COLUMNS) for row in pair):
        raise ValueError(
            "Expected paired direct, mirror, alternate, mesh and rigid readings"
        )
    valid = np.array([[s.valid for s in row] for row in pair])
    if (
        valid.ndim != 3
        or valid.dtype != bool
        or not valid.shape[2]
        or pose not in ("usable", "caution", "rejected")
    ):
        raise ValueError("Check paired supports")
    src = valid[:, :3].all((0, 1))
    use = valid.all((0, 1))
    ids = np.flatnonzero(use)
    info = dict(
        coverage=rounded(use.mean()),
        stations=len(ids),
        sources=int(src.sum()),
        pose=pose,
    )
    if len(ids) < 12 or use.mean() < 0.18 or np.ptp(ids) < 0.22 * len(use):
        return dict(info, status="insufficient", reason="short overlap"), None
    widths = np.array([[s.width[ids] for s in row] for row in pair])
    q = np.array([[s.relief[ids] for s in row] for row in pair])
    # Estimate source tilt without the candidate's visibility mask so
    # editing away a painful region cannot change the measured target.
    src_ids = np.flatnonzero(src)
    cos = np.array(
        [
            [
                turn(s, src_ids if j < 3 else np.flatnonzero(valid[:, j].all(0)))
                for j, s in enumerate(row)
            ]
            for row in pair
        ]
    )
    raw = sag(q)
    # Under extrusion along a tilted axis a centre-to-shoulder optical
    # excursion is inflated by sec(tilt). Retain the uncorrected mm too.
    level = raw * cos[:, :, None, :]
    fraction = 100 * level.mean(-1) / widths
    readings = np.concatenate([widths[..., None], raw, fraction[..., None]], axis=-1)
    d = readings[1] - readings[0]
    # Require integrability of the whole section in BOTH states. A sudden
    # depth jump at one flank can otherwise masquerade as real convexity.
    discrepancy = np.percentile(np.abs(q[..., 0, :] - q[..., 1, :]), 85, axis=-1)
    conflict = (discrepancy > np.maximum(5.0, 0.043 * widths)).any(0)
    conflict_rate = np.mean(conflict, axis=1)
    all_photos = np.array([[s.relief[src_ids] for s in row[:3]] for row in pair])
    all_width = np.array([[s.width[src_ids] for s in row[:3]] for row in pair])
    residual = np.percentile(
        np.abs(all_photos[..., 0, :] - all_photos[..., 1, :]), 85, axis=-1
    )
    source_rate = float(
        np.max(np.mean((residual > np.maximum(5.0, 0.043 * all_width)).any(0), axis=1))
    )
    # Mark the exact stations so revision comparisons can require the same
    # material. Quarantine severe disagreement on shared chords too.
    shared_rate = float(max(conflict_rate[:3]))
    model_rate = float(max(conflict_rate[3:]))
    turn_gap = float(np.max(np.abs(cos[:, :, 0] - cos[:, :, 1])))
    blocked = None
    if max(source_rate, shared_rate) > 0.28:
        blocked = "depth and slope disagree"
    elif model_rate > 0.28:
        blocked = "mesh profile discontinuity"
    elif pose == "rejected":
        blocked = "joint registration"
    elif cos.min() < 0.42 or turn_gap > 0.19:
        blocked = "axial tilt"
    info.update(
        source_conflict=rounded(source_rate),
        shared_conflict=rounded(shared_rate),
        mesh_conflict=rounded(model_rate),
        tilt=cos.round(4).tolist(),
        tilt_gap=rounded(turn_gap),
        common=ids.tolist(),
        reason=blocked,
        corrected_change=np.median(level[1] - level[0], axis=1).round(3).tolist(),
        discrepancy_mm=np.median(discrepancy, axis=2).round(3).tolist(),
    )
    rows = {}
    # The measurements use the same common rays in every column. Compare
    # the medians paired at each station. Retain the full distribution.
    for i, (name, limit) in enumerate(zip(CHANNELS, (7.0, 3.0, 3.0, 1.8))):
        vals = d[:, :, i]
        ref, rep, alt, actual, still = vals
        error = actual - ref
        uncertainty = np.maximum(abs(ref - rep), abs(ref - alt))
        noise = float(np.median(uncertainty))
        # Measure the missing residual after subtracting the change that
        # would also have appeared on the rotated undeformed surface.
        expected = ref - still
        response = actual - still
        target = float(np.median(expected))
        movement = float(np.median(response))
        spread = float(np.median(np.abs(error)))
        status = "inspect"
        reason = blocked
        consistent = float(max(np.mean(expected > 0), np.mean(expected < 0)))
        if noise > limit or np.percentile(uncertainty, 80) > limit * 2.5:
            reason = reason or "repeat sensitivity"
        if reason:
            status = "weak"
        elif spread < limit * 0.62:
            status = "close"
        elif consistent >= 0.7 and abs(target) > max(limit, 1.5 * noise):
            ratio = movement / target
            if ratio < -0.18:
                status = "opposed"
            elif abs(ratio) < 0.16:
                status = "missing"
            elif ratio < 0.58:
                status = "weak_motion"
            elif ratio > 1.75:
                status = "excess"
        elif abs(movement) > 1.5 * limit and abs(target) < 0.63 * limit:
            status = "excess"
        # Endpoint drift can be anatomy, camera placement or a different
        # performed pose. Treat as conditional evidence, never automatic fit.
        rows[name] = dict(
            observed=rounded(np.median(ref)),
            mesh=rounded(np.median(actual)),
            rigid=rounded(np.median(still)),
            alternate=rounded(np.median(alt)),
            mirror=rounded(np.median(rep)),
            target=rounded(target),
            response=rounded(movement),
            source_sign=rounded(consistent),
            station_error=np.abs(error).round(5).tolist(),
            error=None if status == "weak" else rounded(spread),
            raw_error=rounded(spread),
            noise=rounded(noise),
            p90=rounded(np.percentile(abs(error), 90)),
            status=status,
            reason=reason,
        )
    info.update(status="weak" if blocked else "inspect", rows=rows)
    return info, dict(
        ids=ids, readings=readings, profile=q, conflict=conflict, tilt=cos
    )
