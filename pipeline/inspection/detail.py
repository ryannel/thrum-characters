"""Motion at a declared spatial bandwidth, independent of the sculpt solver.

The comparisons operate on the same registered rays for both sources. A
wrinkle shifting between rays and one turning on can produce similar changes.
Use the separate material and temporal tests to distinguish these causes.
"""

from dataclasses import dataclass
import numpy as np
from inspection.measure import blur, support, chord
from inspection.projection import unit
from inspection.score import rounded


def rms(a):
    x = a.astype(np.float64)
    return float(np.sqrt(np.sum(x * x) / max(len(x), 1)))


def cosine(a, b):
    return float(
        np.clip(
            np.sum(a.astype(float) * b) / max(1.0e-10, len(a) * rms(a) * rms(b)),
            -1.0,
            1.0,
        )
    )


def metric(signal, candidate, scatter, floor):
    """Amplitude and phase are both required. Never translate to improve agreement."""
    if (
        signal.shape != candidate.shape
        or len(scatter) != len(signal)
        or not len(signal)
        or floor <= 0.0
        or not np.isfinite(signal + candidate).all()
        or not np.isfinite(scatter).all()
    ):
        raise ValueError("Check detail vectors")
    u = rms(signal)
    v = rms(candidate)
    noise = rms(scatter)
    error = rms(signal - candidate)
    corr = cosine(signal, candidate)
    ratio = v / max(0.01 * floor, u)
    limit = max(floor, noise * 1.45)
    if u < limit:
        state = "excess" if v > max(2.0 * limit, 2.0 * u) else "weak"
    elif error < max(0.35 * u, 0.7 * floor):
        state = "close"
    elif ratio < 0.24:
        state = "missing"
    elif corr < -0.2:
        state = "opposed"
    elif corr < 0.36:
        state = "misdirected"
    elif ratio < 0.68:
        state = "weak_motion"
    elif ratio > 1.55:
        state = "excess"
    else:
        state = "inspect"
    return dict(
        observed=rounded(u),
        mesh=rounded(v),
        noise=rounded(noise),
        error=rounded(error),
        gain=rounded(corr * ratio),
        cosine=rounded(corr),
        amplitude=rounded(ratio),
        status=state,
    )


def band(a, valid, step, scale):
    if not 0.01 <= step <= scale or not np.isfinite(scale):
        raise ValueError("Unresolved frequency")
    return blur(a, valid, scale / step) - blur(a, valid, scale * 3.1 / step)


def photo_signal(image, valid, step, scale):
    rgb = image.astype("f")
    luma = np.maximum(rgb @ np.float32([0.35, 0.49, 0.16]), 12.0)
    return band(np.log(luma), valid, step, scale)


def small_angle_degrees(normal):
    # For differences within the band, report small-angle degrees.
    return np.rad2deg(normal)


def depth_slope(z, normal, valid, step, scale):
    """Local slope from range only. Dot with the mean view normal to reduce
    foreshortening. Check against the independent normal reading."""
    height = band(z, valid, step, scale)
    y, x = np.gradient(height, step)
    return small_angle_degrees(np.stack([-x, y], -1) * normal[:, :, 2:3])


@dataclass
class Bands:
    ok: np.ndarray
    direct: np.ndarray
    alternate: np.ndarray
    mesh: np.ndarray
    points: np.ndarray
    image: np.ndarray
    step: float
    scale: float
    uncertainty: float

    def change(self):
        def difference(x):
            return x[1] - x[0]

        a, b = difference(self.direct), difference(self.alternate)
        return 0.5 * (a + b), difference(self.mesh), 0.5 * (a - b)

    def report(self, zone):
        use = zone & self.ok
        count = int(use.sum())
        area = count * self.step**2
        coverage = count / max(int(zone.sum()), 1)
        result = dict(
            coverage=rounded(coverage),
            area=rounded(area),
            sigma_mm=self.scale,
            registration_mm=rounded(self.uncertainty),
        )
        if coverage < 0.22 or count < 36 or area < max(13.0, 12 * self.scale**2):
            return dict(result, status="insufficient")
        a, b, d = [v[use] for v in self.change()]
        z = (self.points[1] - self.points[0])[use]
        photo = self.image[:, use]
        x = (self.direct[0][use] + self.alternate[0][use]) * 0.5
        neutral = self.mesh[0][use]
        p0 = rms(photo[0])
        p1 = rms(photo[1])
        q = metric(a, b, d, 0.93)
        q.update(
            rest_sensor=rounded(rms(x)),
            rest_mesh=rounded(rms(neutral)),
            rest_drift=rounded(rms(neutral - x)),
            depth_slope=rounded(rms(z)),
            depth_agreement=rounded(cosine(a, z)),
            image_rest=rounded(p0),
            image_pose=rounded(p1),
            image_delta=rounded(rms(photo[1] - photo[0])),
            p90=rounded(np.percentile(np.linalg.norm(a - b, axis=1), 90)),
            image_increase=bool(p1 > 1.35 * p0 and p1 > 0.014),
        )
        if self.uncertainty > 2.1 * self.scale:
            # The RMS amounts are informative but phase can be wrong.
            q["status"] = "weak"
            q["phase_uncertain"] = True
        return dict(result, **q)


def measure(pair, frames, *, scale=0.84):
    step = pair.plane.step
    if len(pair.reference) != 2 or len(frames) != 2 or not (step <= scale < 12.0):
        raise ValueError("Check sampling scale")
    seq = pair.reference
    ok = np.logical_and.reduce(
        [d.valid for r in seq for d in r]
        + [(v.part == 1) & (v.normal[..., 2] > 0.37) for v in frames]
    )
    safe = ok.copy()
    obs = [[], []]
    surface = []
    depth = []
    image = []
    for i, fr in enumerate(frames):
        mean = unit(seq[0][i].normal + seq[1][i].normal)
        safe &= mean[..., 2] > 0.42
        if i == 0:
            safe &= chord(mean - fr.normal) < 37.0
        for j in range(2):
            z = seq[j][i]
            obs[j].append(
                small_angle_degrees(band(z.normal[:, :, :2], ok, step, scale))
            )
        # The mesh normals must come from the evaluated triangles. Normal
        # textures, the solver's target height and UV maps are never inputs.
        surface.append(small_angle_degrees(band(fr.normal[:, :, :2], ok, step, scale)))
        depth.append(
            depth_slope((seq[0][i].z + seq[1][i].z) * 0.5, mean, ok, step, scale)
        )
        image.append(photo_signal((pair.rest, pair.live)[i], ok, step, scale))
    safe &= support(ok, step, max(1.25, 2.1 * scale))
    return Bands(
        safe,
        np.stack(obs[0]),
        np.stack(obs[1]),
        np.stack(surface),
        np.stack(depth),
        np.stack(image),
        step,
        scale,
        pair.row["residual_px"][0] * pair.row["pitch"],
    )


def record(book, case, regions, bands):
    for name, zone in regions.areas():
        q = bands.report(zone)
        value = q.pop("error", None)
        state = q.pop("status")
        book.add(
            case,
            name,
            "detail" + str(round(bands.scale * 1000)),
            state,
            "deg",
            error=value,
            tolerance=0.3,
            coverage=q.pop("coverage"),
            details=q,
        )
