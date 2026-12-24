"""Directional residuals, support and conservative triage. No global pass score."""

import numpy as np
from inspection.measure import chord


def rounded(x):
    return round(float(x), 4)


def compare_field(a, b, noise, floor, vector=False):
    """Distinguish a missing signal from one of the right size but wrong direction."""
    if len(a) == 0 or not (
        np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(noise).all()
    ):
        raise ValueError("No valid field")
    amplitude = chord if vector else np.abs
    x = amplitude(a)
    y = amplitude(b)
    e = amplitude(a - b)
    ref = np.median(x)
    mesh = np.median(y)
    active = x > np.maximum(floor, noise * 1.35)
    surplus = (y > np.maximum(floor, noise * 1.35)) & (x < floor) & (noise < floor)
    take = active if np.any(active) else np.ones(len(x), bool)
    dot = np.sum((a[take] * b[take]).astype(float))
    norm_a = np.sum(a[take].astype(float) ** 2)
    norm_b = np.sum(b[take].astype(float) ** 2)
    gain = dot / max(1.0e-10, norm_a)
    agreement = np.clip(dot / max(1.0e-10, np.sqrt(norm_a * norm_b)), -1.0, 1.0)
    state = "inspect"
    if np.mean(active) < 0.16 or active.sum() < 18:
        state = "excess" if np.mean(surplus) > 0.4 else "weak"
    elif np.median(e[take]) < floor * 0.75:
        state = "close"
    elif gain < -0.15:
        state = "opposed"
    elif np.sqrt(norm_b / max(1.0e-10, norm_a)) < 0.64:
        state = "missing" if gain < 0.1 else "weak_motion"
    elif agreement < 0.45:
        state = "misdirected"
    elif gain > 1.55:
        state = "excess"
    elif gain < 0.60:
        state = "weak_motion"
    elif agreement > 0.74 and np.median(e[take]) <= max(
        floor, 0.5 * np.median(x[take])
    ):
        state = "close"
    ans = dict(
        status=state,
        signal=rounded(active.mean()),
        observed=rounded(ref),
        mesh=rounded(mesh),
        gain=rounded(gain),
        cosine=rounded(agreement),
        noise=rounded(np.median(noise)),
        median_error=rounded(np.median(e)),
        p90_error=rounded(np.percentile(e, 90)),
    )
    if not vector:
        ans.update(
            observed_signed=rounded(np.median(a)), mesh_signed=rounded(np.median(b))
        )
    return ans


def zones(regions, m, step):
    report = {}
    for name, zone in regions.areas():
        count = int(zone.sum())
        use = zone & m["overlap"]
        row = dict(
            area=rounded(count * step**2),
            coverage=rounded(use.sum() / max(count, 1)),
            source_coverage=rounded((zone & m["source_ok"]).sum() / max(count, 1)),
            mesh_coverage=rounded((zone & m["mesh_ok"]).sum() / max(count, 1)),
        )
        report[name] = row
        if row["area"] < 14 or use.sum() * step**2 < 12 or row["coverage"] < 0.28:
            row.update(status="insufficient")
            continue
        row.update(
            status="measured", rest_angle=rounded(np.median(m["rest_normal"][use]))
        )
        for field, label, threshold in (
            ("normal", "turn_deg", 2.0),
            ("z", "range_mm", 1.3),
        ):
            noise = m["noise_" + field][use]
            stress = m["stress_" + field][use]
            uncertainty = np.hypot(noise, stress)
            if field == "z":
                uncertainty = np.hypot(uncertainty, max(m["anchor_mad"][:2]))
            row[label] = compare_field(
                m["ref_" + field][use],
                m["mesh_" + field][use],
                uncertainty,
                threshold,
                field == "normal",
            )
            row[label].update(
                mirror=rounded(np.median(noise)),
                registration=rounded(np.median(stress)),
            )
    return report
