"""Camera-space shape change on a body chart carried by projected joints.

Use the same millimetre cross-sections on the actor and on the mesh. Only the
origin and direction of a strip follow the measured endpoints. Never stretch
its width to fit a silhouette. This is regional evidence, not material tracking.
"""

from dataclasses import dataclass
import numpy as np
import cv2
from inspection.kinetics import length
from inspection.projection import unit
from inspection.measure import Reading, blur, support, chord
from inspection.score import compare_field, rounded


@dataclass(frozen=True)
class Strip:
    name: str
    ids: tuple
    links: tuple
    radius: float
    extent: float
    patches: tuple


def strips():
    # Landmarks follow body_pose.POINTS. 12 and 13 are the shoulder/hip midpoints.
    torso = (
        "clavicle chest scapula trapezius back abdomen lumbar hip pelvis seat axilla"
    )
    for s, side in enumerate(("left", "right")):
        for name, ids, links, w, h, regions in [
            (
                "shoulder",
                (0, 2),
                "upper_arm",
                86,
                108,
                "clavicle deltoid trapezius axilla biceps triceps scapula chest back",
            ),
            (
                "upper_arm",
                (0, 2),
                "upper_arm",
                64,
                0,
                "deltoid biceps triceps elbow_inner elbow_outer",
            ),
            (
                "elbow",
                (0, 2, 10),
                "upper_arm forearm",
                62,
                108,
                "biceps triceps elbow_inner elbow_outer forearm",
            ),
            (
                "forearm",
                (2, 10),
                "forearm",
                52,
                0,
                "forearm elbow_inner elbow_outer wrist",
            ),
            ("wrist", (2, 10), "forearm", 55, -74, "forearm wrist hand digits"),
            ("flank", (0, 4), "flank", 118, 0, torso),
            ("hip", (0, 4, 6), "flank thigh", 121, 134, torso + " thigh hamstring"),
            (
                "thigh",
                (4, 6),
                "thigh",
                105,
                0,
                "thigh hamstring hip seat pelvis knee_front knee_back",
            ),
            (
                "knee",
                (4, 6, 8),
                "thigh shin",
                84,
                142,
                "knee_front knee_back thigh hamstring shin calf",
            ),
            ("shin", (6, 8), "shin", 72, 0, "knee_front knee_back shin calf ankle"),
            ("ankle", (6, 8), "shin", 69, -85, "ankle heel foot toes shin calf"),
        ]:
            yield Strip(
                side + "_" + name,
                tuple(i + s for i in ids),
                tuple(side + "_" + j for j in links.split()),
                w,
                h,
                tuple(side + "_" + tag for tag in regions.split()),
            )
    yield Strip(
        "trunk",
        (12, 13),
        ("left_flank", "right_flank"),
        196,
        0,
        tuple(s + "_" + tag for s in ("left", "right") for tag in torso.split()),
    )


def anchors(xy):
    if xy.shape != (12, 2) or not np.isfinite(xy).all():
        raise ValueError("Check body anchors")
    return np.vstack([xy, xy[:2].mean(0), xy[4:6].mean(0)])


@dataclass
class Grid:
    pixels: np.ndarray
    basis: np.ndarray
    step: np.ndarray


def grid(strip, xy, scale, height, resolution=3.0):
    """Fixed cross-axis. A hinge follows two half segments at a common joint."""
    if (
        not 0.007 < scale < 18.0
        or not 640.0 < height < 2700
        or not 1 <= resolution <= 9
    ):
        raise ValueError("Check image registration")
    p = anchors(xy)[list(strip.ids)].astype(float)
    if len(p) not in (2, 3) or strip.radius <= 0:
        raise ValueError("Check chart")
    d = np.diff(p, axis=0) / scale
    if np.min(length(d)) < 0.035 * height:
        raise ValueError("Collapsed segment")
    axis = unit(d).mean(0)
    if length(axis) < 0.35:
        raise ValueError("Folded segment")
    axis = unit(axis)
    normal = np.array([axis[1], -axis[0]])
    ratio = height / 1700.0
    w = strip.radius * ratio
    x = np.linspace(-w, w, 2 * round(w / resolution) + 1)
    if strip.extent:
        h = abs(strip.extent) * ratio
        y = np.linspace(-h, h, 2 * round(h / resolution) + 1)
        if len(p) == 3:
            center = (
                p[1]
                + np.where(y[:, None] <= 0, unit(d[0]), unit(d[1])) * y[:, None] * scale
            )
        else:
            center = p[0 if strip.extent > 0 else 1] + axis * y[:, None] * scale
    else:
        if len(p) != 2:
            raise ValueError("Check hinge length")
        h = length(d[0])
        y = np.linspace(0, h, 91)
        center = p[0] + y[:, None] * axis * scale
    uv = center[:, None] + x[:, None] * normal * scale
    basis = np.array([[*normal, 0.0], [*-axis, 0.0], [0.0, 0.0, 1.0]]) * [
        1.0,
        -1.0,
        1.0,
    ]
    return Grid(uv, basis, np.array([x[1] - x[0], y[1] - y[0]]))


def sensor(direction, points, silhouette, scale):
    """Convert point-map units to camera mm by a robust vertical baseline."""
    if (
        points.shape != direction.shape
        or points.shape != (*silhouette.shape, 3)
        or not np.isfinite(points).all()
        or not np.isfinite(direction).all()
        or not 0.007 < scale < 18
        or silhouette.dtype != bool
    ):
        raise ValueError("Check body fields")
    n = unit(direction)
    inner = support(silhouette, 1.0, 2.2)
    valid = inner & (points[..., 2] > 0) & (n[..., 2] > 0.18)
    if valid.sum() < 1200:
        raise ValueError("Missing subject")
    z = points[..., 2]
    median = float(np.median(z[valid]))
    baseline = float(np.ptp(np.percentile(points[..., 1][valid], [3, 97])))
    if baseline < 1.0e-7:
        raise ValueError("Degenerate range scale")
    valid &= abs(z - median) < 0.68 * baseline
    y, x = np.nonzero(valid)
    if len(y) < 0.46 * inner.sum():
        raise ValueError("Missing range support")
    pixels = np.ptp(np.percentile(y, [3, 97]))
    dynamic = np.ptp(np.percentile(points[..., 1][valid], [3, 97]))
    if dynamic < 1.0e-7 or pixels < 0.29 * len(z):
        raise ValueError("Check vertical baseline")
    pitch = float(dynamic / pixels)
    depth = (median - z) * (1.0 / scale / pitch)
    return Reading(n, np.where(valid, depth, 0.0), valid, pitch)


@dataclass
class Sample:
    n: np.ndarray
    z: np.ndarray
    valid: np.ndarray
    step: np.ndarray


def smooth(reading, scale, sigma=4.5):
    spread = sigma * scale
    n = unit(blur(reading.normal, reading.valid, spread))
    z = blur(reading.z, reading.valid, spread)
    return Reading(n, z, support(reading.valid, 1.0 / scale, sigma), reading.pitch)


def sample(reading, g, allowed=None):
    if allowed is not None and (
        allowed.shape != reading.valid.shape or allowed.dtype != bool
    ):
        raise ValueError("Check visible chart support")

    def take(a, mode=cv2.INTER_LINEAR):
        return cv2.remap(a.astype("f", copy=False), g.pixels.astype("f"), None, mode)

    use = take(reading.valid) > 0.999
    if allowed is not None:
        use &= take(allowed) > 0.99
    n = unit(take(reading.normal) @ g.basis.T)
    return Sample(n, take(reading.z), use, g.step)


def rotation(vector):
    """Shortest rotation taking the mean facing direction to camera z."""
    a = unit(vector)
    if a[2] < 0.10:
        raise ValueError("Check facing")
    v = np.cross(a, [0, 0, 1.0])
    x, y, z = v
    w = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + w + (w @ w) / (1 + a[2])


def remove_plane(dz, mask):
    """Remove constant range gauge and one tilt. Record all nuisance terms."""
    y, x = np.indices(mask.shape, dtype=float)
    a = np.stack([x, y, np.ones_like(x)], -1)
    p = a[mask]
    z = dz[mask].astype(float)
    scale = np.ones(len(z))
    for _ in range(4):
        coeff, _, rank, _ = np.linalg.lstsq(scale[:, None] * p, scale * z, rcond=None)
        if rank != 3:
            raise ValueError("Degenerate surface support")
        scale = 1.0 / np.sqrt(1.0 + ((z - p @ coeff) / 12.0) ** 2)
    return dz - a @ coeff, coeff


@dataclass
class Change:
    normal: np.ndarray
    depth: np.ndarray
    turn: np.ndarray
    affine: np.ndarray


def changes(pair, mask):
    first, last = pair
    center = np.array([unit(np.mean(q.n[mask], axis=0)) for q in pair])
    n = [q.n @ rotation(a).T for q, a in zip(pair, center)]
    depth, tilt = remove_plane(last.z - first.z, mask)
    return Change(n[1] - n[0], depth, center[1] - center[0], tilt)


def drift(frame, spread):
    # Sensitivity to moving the chart origin, in its original mm spacing.
    # Run after smoothing and keep samples away from eroded boundaries.
    def sensitivity(x):
        a, b = np.gradient(x, *frame.step[::-1], axis=(0, 1))
        s = a * a + b * b
        return np.sqrt(s.sum(-1) if s.ndim == 3 else s) * spread

    return np.rad2deg(sensitivity(frame.n)), sensitivity(frame.z)


def compare(photo, model, stress=(5.0, 5.0)):
    """Use one common set of rays for all four independent estimates and mesh.

    A co-rotating normal and de-trended depth comparison retains local relief.
    Return the removed global turn and tilt to avoid reporting rigid alignment
    as evidence of correct tissue deformation.
    """
    if len(photo) != 2 or len(model) != 2 or any(len(r) != 2 for r in photo):
        raise ValueError("Check repeats and states")
    q = (*photo[0], *photo[1], *model)
    if any(
        v.valid.shape != model[0].valid.shape
        or v.valid.dtype != bool
        or v.n.shape != (*v.valid.shape, 3)
        or v.z.shape != v.valid.shape
        or not np.isfinite(v.z).all()
        or not np.isfinite(v.n).all()
        for v in q
    ):
        raise ValueError("Check aligned surfaces")
    if len(stress) != 2 or any(not 0 <= value < 100 for value in stress):
        raise ValueError("Check sensitivity offsets")
    mask = np.logical_and.reduce([s.valid for s in q])
    ok = (
        cv2.erode(
            mask.astype("B"),
            np.ones((3, 3), "B"),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    rest = unit(photo[0][0].n + photo[1][0].n)
    mismatch = chord(rest - model[0].n)
    # A misplaced centre line may be sampling a different limb or backdrop.
    ok &= (mismatch < 42.0) & (rest[..., 2] > 0.35) & (model[0].n[..., 2] > 0.35)
    weight = rounded(ok.mean())
    result = dict(
        coverage=weight,
        pixels=int(ok.sum()),
        area=rounded(ok.sum() * np.prod(model[0].step)),
        start_overlap=rounded(mask.mean()),
        reference_coverage=rounded(
            np.logical_and.reduce([v.valid for v in q[:4]]).mean()
        ),
        mesh_coverage=rounded((q[-1].valid & q[-2].valid).mean()),
    )
    if weight < 0.13 or ok.sum() < 100 or result["area"] < 590:
        return dict(**result, status="insufficient"), None
    first, second, mesh = (changes(pair, ok) for pair in (*photo, model))
    pub = {}
    stress_n, stress_z = [
        np.sqrt(sum(v * v for v in values) * 0.5)
        for values in zip(
            *[drift(p, s) for pair in photo for p, s in zip(pair, stress)]
        )
    ]
    for attr, name, gate, bound, is_vector in [
        ("normal", "turn_deg", 5.0, stress_n, True),
        ("depth", "relief_mm", 4.0, stress_z, False),
    ]:
        a, b, m = [getattr(i, attr) for i in [first, second, mesh]]
        change = 0.5 * (a + b)
        mirror = chord(a - b) * 0.5 if is_vector else np.abs(a - b) * 0.5
        guard = np.hypot(mirror, bound)
        stats = compare_field(change[ok], m[ok], guard[ok], gate, is_vector)
        stats.update(
            mirror=rounded(np.median(mirror[ok])),
            sensitivity=rounded(np.median(bound[ok])),
        )
        # Large flexions can correlate well despite obvious residuals.
        # A directional match alone cannot certify the shape.
        if stats["status"] == "close" and (
            stats["median_error"] > gate or stats["p90_error"] > 2.0 * gate
        ):
            stats["status"] = "inspect"
        result[name] = stats
        pub[attr] = dict(observed=change, mesh=m, noise=guard)
    turn = (first.turn + second.turn) / 2
    result.update(
        status="measured",
        rest_angle=rounded(np.median(mismatch[ok])),
        whole_turn=dict(
            observed=rounded(chord(turn)),
            mesh=rounded(chord(mesh.turn)),
            error=rounded(chord(turn - mesh.turn)),
            repeat=rounded(chord(first.turn - second.turn) * 0.5),
        ),
        plane=[q.affine.tolist() for q in (first, second, mesh)],
    )
    return result, dict(pub, ok=ok)
