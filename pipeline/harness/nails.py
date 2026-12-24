"""Identify the nail plates on HM08, then locate a distal crescent in an image."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import cv2
import numpy as np
from base import obj, T, ramp
from harness.space import ASSETS

MASKS = {
    "toenails": "029404d4efadbfd84cf7a9c9d9b1d93c6ba9b806a85897d52474a6f8edc803a4",
    "fingernails": "0828222964a14c14a46e72445f549a2124de06f072daab71e5a6716324c37362",
}


@lru_cache(maxsize=2)
def nail_faces(kind):
    path = ASSETS / "src/mpfb/data/textures" / ("mpfb_" + kind + ".jpg")
    if hashlib.sha256(path.read_bytes()).hexdigest() != MASKS[kind]:
        raise ValueError("Check pinned CC0 nail mask")
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    count, labels, _, _ = cv2.connectedComponentsWithStats((im > 127).astype("u1"))
    if count != 11:
        raise ValueError("Expected ten disconnected nail regions")
    v, vt, q, qt, g = obj(T / "base.obj")
    select = g["body"]
    idx = vt[qt[select]].mean(1)
    w, h = im.shape[::-1]
    u, vv = np.rint(idx * [w, -h] + [-0.5, h - 0.5]).astype(int).T
    mark = labels[vv, u]
    bank = {}
    for i in range(1, 11):
        faces = np.flatnonzero(mark == i)
        if len(faces) < 5:
            raise ValueError("Mask is not on the body UVs")
        centre = v[q[select][faces]].mean((0, 1))
        side = "Left" if centre[0] > 0 else "Right"
        bank.setdefault(side, []).append((centre, faces))
    if any(len(part) != 5 for part in bank.values()):
        raise ValueError("Nails are not bilateral")
    return {
        side: [ids for point, ids in sorted(part, key=lambda a: abs(a[0][0]))]
        for side, part in bank.items()
    }


def support(q, faces):
    ids, counts = np.unique(q[faces], return_counts=True)
    return ids, counts / counts.sum()


def template(x, y, w, h, ang):
    """Distal pale crescent, darker cuticle, rounded nail plate. Angles are in radians."""
    a, b = np.cos(ang), np.sin(ang)
    u = 2 * (x * a + y * b) / w
    t = -x * b + y * a
    side = np.sqrt(np.clip(1.0 - u**2, 0.0, 1.0))
    base = h * (0.20 - 0.69 * side)
    end = h * (0.26 + 0.23 * u * u)
    if h / w < 0.29:
        # A low grazing angle sees two curved, nearly parallel boundaries.
        end = 0.12 * h + 0.15 * w * u * u
        base = end - h * (0.42 + 0.37 * side)
    blur = np.clip(0.065 * h, 0.84, 2.1)
    within = ramp(1.09, 0.92, abs(u))
    plate = within * ramp(-blur, blur, t - base) * ramp(blur, -blur, t - end)

    def line(d, k=1.0):
        return np.exp(-0.5 * (d / (k * blur)) ** 2)

    edge = within * (
        0.95 * line(t - end)
        - 0.74 * line(t - end - 1.85 * blur)
        - 0.52 * line(t - base + blur, 1.35)
    )
    edge -= (
        0.48
        * line((abs(u) - 1) * w * 0.5)
        * ramp(-2 * blur, 0, t - base)
        * ramp(h * 0.5, h * 0.1, t)
    )
    pattern = edge + 0.38 * plate
    return pattern, plate


@dataclass
class Proposal:
    xy: np.ndarray
    width: float
    height: float
    pitch: float
    score: float
    certainty: float

    def outline(self):
        u = np.linspace(-1, 1, 25)
        b = self.height * (0.2 - 0.69 * np.sqrt(np.maximum(0, 1 - u * u)))
        t = self.height * (0.26 + 0.23 * u * u)
        xy = np.c_[np.r_[u, u[::-1]] * self.width * 0.5, np.r_[b, t[::-1]]]
        a, c = np.cos(self.pitch), np.sin(self.pitch)
        if self.width and self.height / self.width < 0.29:
            t = 0.12 * self.height + 0.15 * self.width * u * u
            b = t - self.height * (0.42 + 0.37 * np.sqrt(np.maximum(0, 1 - u * u)))
            xy = np.c_[np.r_[u, u[::-1]] * self.width * 0.5, np.r_[b, t[::-1]]]
        return xy @ np.array([[a, c], [-c, a]]) + self.xy


def responses(
    rgb,
    mask,
    pitch,
    centre,
    width,
    angle=0.0,
    height=0.52,
    *,
    colour=True,
    sweep=False,
    plantar=False,
):
    """Return local peaks, all quantities other than angle and pitch in pixels."""
    if pitch <= 0 or width < 9 or not np.isfinite(centre).all():
        raise ValueError("Invalid scale for nail search")
    radius = round((35.0 if sweep else (16.8 if colour else 11.8)) / pitch)
    half = round(0.88 * width)
    pad = radius + half
    x, y = np.rint(centre).astype(int)
    if x < pad or y < pad or x + pad >= rgb.shape[1] or y + pad >= rgb.shape[0]:
        return []
    crop = np.s_[y - pad : y + pad + 1, x - pad : x + pad + 1]
    patch = np.maximum(rgb[crop].astype("f"), 15.0)
    valid = mask[crop]
    # Penalize peaks at an image boundary. Contrast alone would prefer the ground shadow.
    air = cv2.distanceTransform(valid.astype("u1"), cv2.DIST_L2, 5)
    color = np.log(patch)
    intensity = color @ np.array([0.50, 0.36, 0.14], "f")
    tint = color[:, :, 1] - color[:, :, 0]

    def highpass(a, sigma):
        return a - cv2.GaussianBlur(a, (0, 0), sigma)

    signal = highpass(intensity, 1.34 / pitch) + 0.32 * highpass(tint, 1.8 / pitch)
    signal = np.clip(signal, -0.17, 0.17) * ramp(0.3, 1.1, air * pitch)
    signal = signal.astype("f")
    if colour:
        white = color[:, :, 2] - color[:, :, 0]
        safe = valid.astype("f") * ramp(0.3, 1.5, air * pitch)

        def local(a, sigma):
            return cv2.GaussianBlur((a * safe).astype("f"), (0, 0), sigma) / np.maximum(
                0.04, cv2.GaussianBlur(safe.astype("f"), (0, 0), sigma)
            )

        pale = np.clip(white - local(white, 2.4 / pitch), -0.14, 0.14) * safe
        luminance = (
            np.clip(intensity - local(intensity, 1.4 / pitch), -0.08, 0.08) * safe
        )
        signal = (luminance + 0.94 * pale).astype("f")
        amplitude = cv2.GaussianBlur(signal * signal, (0, 0), 1.2 / pitch)
        signal /= np.sqrt(0.00052 + amplitude)
        pale = np.ascontiguousarray(pale, dtype="f")
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    xx = xx.astype("f")
    yy = yy.astype("f")
    size = 2 * radius + 1
    best = np.full((size, size), -0.5, "f")
    shapes = np.zeros((size, size, 3), "f")
    # Use the same template family for all ten digits and all cameras.
    for scale in (0.76, 0.97, 1.19, 1.40):
        w = width * scale
        for aspect in (0.16, 0.25, 0.31, 0.49, 0.69, 0.88):
            h = w * aspect
            for turn in np.arange(-3, 4) * 0.228:
                ang = angle + turn
                pattern, plate = template(xx, yy, w, h, ang)
                pattern = highpass(pattern.astype("f"), 1.34 / pitch)
                corr = cv2.matchTemplate(signal, pattern, cv2.TM_CCORR_NORMED)
                if colour:
                    plaque = highpass(plate.astype("f"), 2.4 / pitch)
                    tint_match = cv2.matchTemplate(pale, plaque, cv2.TM_CCORR_NORMED)
                    corr = 0.78 * corr + 0.48 * tint_match
                score = (
                    corr
                    - 0.018 * (turn / 0.55) ** 2
                    - 0.014 * ((aspect - height) / 0.38) ** 2
                    - 0.022 * ((scale - 1.0) / 0.36) ** 2
                )
                use = score > best
                best[use] = score[use]
                shapes[use] = w, h, ang
    dx, dy = np.meshgrid(np.arange(-radius, radius + 1), np.arange(-radius, radius + 1))
    avail = air[half:-half, half:-half]
    dist = np.hypot(dx, dy) * pitch
    score = (best * ramp(0.19, 0.42, avail / width) - 0.00119 * dist**2).astype("f")
    if colour:
        score = (best * ramp(0.28, 0.61, avail / width) - 0.00076 * dist**2).astype("f")
    if sweep:
        # A local anchor can be a whole toe out in an oblique image. Keep many
        # plausible peaks until the entire row has been assigned.
        support = cv2.GaussianBlur(pale if colour else signal, (0, 0), width * 0.136)[
            half:-half, half:-half
        ]
        score = (
            best
            * ramp(0.16, 0.42, avail / width)
            * (0.45 + 0.55 * ramp(0.004, 0.033, support))
            - 0.000079 * dist**2
            - 0.00014 * (dy * pitch) ** 2
        ).astype("f")
    if plantar:
        # Projected plate width is of the same order as the remaining visible
        # distal pad below it. A cast shadow at the floor has no pad below.
        bottom = np.max(np.where(mask, np.arange(mask.shape[0])[:, None], -1), axis=0)
        remaining = (bottom[x + dx] - (y + dy)) / np.maximum(shapes[:, :, 0], 1.0)
        score -= 0.22 * ramp(0.74, 0.37, remaining) + 0.19 * ramp(1.51, 2.24, remaining)
        score -= (
            0.18
            * ramp(0.92, 0.66, shapes[:, :, 0] / width)
            * ramp(9.0, 13.0, width * pitch)
        )
        # Reject the transition band between the subject and ground.
        score -= 0.19 * ramp(0.64, 0.33, avail / np.maximum(shapes[:, :, 0], 1.0))
    maxima = cv2.dilate(score, np.ones((9, 9), "u1"))
    ids = np.flatnonzero((score == maxima) & (best > 0.025) & (avail > width * 0.15))
    ids = ids[np.argsort(-score.ravel()[ids])[: (54 if sweep else 20)]]
    out = []
    for i, j in zip(*np.unravel_index(ids, score.shape)):
        u, v, t = shapes[i, j]
        out.append(
            Proposal(
                np.array([x + j - radius, y + i - radius]),
                float(u),
                float(v),
                float(t),
                float(score[i, j]),
                float(best[i, j]),
            )
        )
    return out


def chain(sets, origin, pitch, sweep=False):
    """Find a coherent ordering. Individual weak peaks may remain unmatched."""
    if len(sets) == 0 or len(sets) != len(origin) or not pitch > 0:
        raise ValueError("Missing predicted digit")
    options = []
    values = []
    choices = []
    for i, group in enumerate(sets):
        group = list(group) + [
            Proposal(np.asarray(origin[i]), 0.0, 0.0, 0.0, 0.062, 0.0)
        ]
        options.append(group)
        likelihood = np.array([p.score for p in group])
        if i == 0:
            values.append(likelihood)
            continue
        uv = np.array([p.xy for p in group])
        prev = np.array([p.xy for p in options[i - 1]])
        actual = uv[:, None] - prev[None, :]
        expected = origin[i] - origin[i - 1]
        dev = np.linalg.norm(actual - expected, axis=2) * pitch
        offset = np.maximum(
            0.55 - (actual @ expected) / max(1.0, expected @ expected), 0.0
        )
        cost = (0.00135 if sweep else 0.0024) * dev**2 + 1.6 * offset
        step = values[-1][None] - cost
        choices.append(step.argmax(1))
        values.append(likelihood + step.max(1))
    path = [np.argmax(values[-1])]
    for back in choices[::-1]:
        path.append(back[path[-1]])
    return [s[j] for s, j in zip(options, path[::-1])]
