"""Attach profile anatomy before integrating gradients on a connected head."""

import numpy as np
import cv2


def contrast(normal, pitch):
    """High-pass vectors in camera coordinates. Pitch is metres per pixel."""
    n = np.asarray(normal, np.float32)
    if n.ndim != 3 or n.shape[2] != 3 or not np.isfinite(n).all() or not (pitch > 0):
        raise ValueError("Check normals and physical image scale")
    sigma = max(0.001 / pitch, 0.7)
    a = cv2.GaussianBlur(n, (0, 0), sigma)
    b = cv2.GaussianBlur(a, (0, 0), max(2 * sigma, 0.007 / pitch))
    g = a - b
    return g / np.sqrt(0.025 + np.sum(g * g, axis=2, keepdims=True))


def register(predicted, observed, centre, pitch):
    """Find a bounded 2D translation and scale about an anatomical reference.

    Search at a common physical resolution regardless of source format.
    A zero-translation prior and a quality gate keep smooth fields stationary.
    """
    if predicted.shape != observed.shape or pitch <= 0 or not np.isfinite(pitch):
        raise ValueError("Expected matched frames and positive pitch")
    sx, sy = map(float, centre)
    sample = 0.0006
    factor = sample / pitch
    x, y = np.meshgrid(
        np.arange(-115, 116, dtype=np.float32), np.arange(-108, 109, dtype=np.float32)
    )

    def feature(a):
        return contrast(
            cv2.remap(
                a.astype(np.float32),
                sx + factor * x,
                sy + factor * y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ),
            sample,
        )

    ref = feature(predicted)
    target = feature(observed)
    if np.max(np.abs(ref)) < 0.08 or np.max(np.abs(target)) < 0.08:
        return np.zeros(2), 1.0, 0.0
    # +/- 43.2 mm laterally, 21.6 vertically.
    px, py = 72, 36
    u, w = x[py:-py, px:-px], y[py:-py, px:-px]
    mass = np.exp(-0.5 * ((u / 32) ** 4 + (w / 54) ** 4)).astype(np.float32)
    norm = cv2.matchTemplate(np.sum(target * target, axis=2), mass, cv2.TM_CCORR)
    a, b = np.meshgrid(np.arange(-px, px + 1), np.arange(-py, py + 1))
    penalty = 0.08 * (a / px) ** 2 + 0.08 * (b / py) ** 2
    best = (-np.inf, None, None)
    for scale in (0.90, 0.95, 1.0, 1.05, 1.10, 1.15, 1.20, 1.25):
        patch = cv2.remap(
            ref,
            (u / scale + 115).astype("f"),
            (w / scale + 108).astype("f"),
            cv2.INTER_LINEAR,
        )
        weighted = patch * mass[:, :, None]
        length = float(np.sum(patch * weighted))
        if length < 1.0e-5:
            continue
        score = cv2.matchTemplate(target, weighted, cv2.TM_CCORR) / np.sqrt(
            np.maximum(1.0e-5, length * norm)
        )
        value = score - penalty - 0.035 * ((scale - 1) / 0.25) ** 2
        j, i = np.unravel_index(value.argmax(), value.shape)
        if value[j, i] > best[0]:
            best = (value[j, i], np.array([a[j, i], b[j, i]]) * factor, scale)
    score, offset, scale = best
    if score < 0.28:
        return np.zeros(2), 1.0, max(0.0, float(score))
    return offset, float(scale), float(score)


def elastic_shift(v, centre, direction, scale, amount=1.0):
    """Integrate a smooth velocity over the side of the cranium in metres."""
    from base import ramp

    if not (
        0.7 <= scale <= 1.4 and 0 <= amount <= 1 and np.linalg.norm(direction) < 0.045
    ):
        raise ValueError("Profile correction outside calibration range")
    p = v.copy()
    # Follow the tissue as the anchor moves. A single linear displacement
    # would compress the posterior skull below the local stretch bound.
    for i in range(12):
        c = centre + direction * i / 12 * amount
        r = p - c
        dist = np.sqrt(
            (r[:, 2] / 0.044) ** 2 + (r[:, 1] / 0.069) ** 2 + (r[:, 0] / 0.044) ** 2
        )
        w = ramp(1.70, 0.47, dist)
        scale_w = ramp(1.09, 0.45, dist)
        motion = np.broadcast_to(direction, v.shape).copy()
        motion[:, 1:] += np.log(scale) * r[:, 1:] * scale_w[:, None]
        p += motion * (w * amount / 12)[:, None]
    return p


def consensus(probes):
    """Separate anatomical displacement from differences between turn images."""
    out = {}
    rows = list(probes.values())
    confidence = np.array([max(0.0, d["corr"] - 0.28) for d in rows])
    if not confidence.any():
        return probes
    w = confidence / confidence.sum()
    mean = np.asarray([d["mm"] for d in rows]).T @ w
    size = np.asarray([d["scale"] for d in rows]) @ w
    for name, p in probes.items():
        d = np.asarray(p["mm"]) - mean
        residual = (
            d * (0.8 / np.sqrt(1.0 + (np.linalg.norm(d) / 2.0) ** 2))
            if p["corr"] >= 0.28
            else 0
        )
        out[name] = dict(
            p,
            mm=(mean + residual).tolist(),
            scale=float(0.82 * size + 0.18 * p["scale"]),
        )
    return out


def supported(v, probes):
    """Only integrate the fraction of detail supported by both profiles."""
    from base import ramp

    weights = np.zeros(len(v))
    for name, anchor in probes.items():
        centre = (
            np.asarray(anchor["anchor"]) + np.r_[0.0, np.asarray(anchor["mm"]) * 0.001]
        )
        r = (v - centre) / [0.035, 0.059, 0.042]
        weights = np.maximum(weights, ramp(1.35, 0.72, np.linalg.norm(r, axis=1)))
    return weights
