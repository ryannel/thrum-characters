"""Find persistent, slightly leaning binding edges on a rectified single shelf."""

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import maximum_filter1d, gaussian_filter1d


@dataclass
class Cuts:
    # Each row of tracks holds normalized x at a set of equally spaced heights.
    tracks: np.ndarray
    method: str
    confidence: list[float]

    @property
    def count(self):
        return len(self.tracks) - 1

    def at(self, y):
        return np.stack(
            [np.interp(y, np.linspace(0, 1, len(xs)), xs) for xs in self.tracks]
        )

    def summary(self):
        return dict(
            count=self.count,
            method=self.method,
            seams=self.tracks.round(6).tolist(),
            scores=self.confidence,
        )


def regular_grid(strength, h):
    """Treat an atlas as periodic only if the great majority of its cuts have evidence."""
    width = len(strength) + 1
    strength = np.maximum(0, strength - np.median(strength))
    wide = maximum_filter1d(strength, size=5)
    threshold = max(np.percentile(strength, 93), 2.6)
    best, count = 0, None
    for n in range(4, int(width / (h * 0.058)) + 1):
        m = np.rint(np.arange(1, n) * width / n).astype(int) - 1
        values = wide[m]
        coverage = np.mean(values > threshold)
        # Prefer the fundamental over every second or third boundary.
        quality = (
            coverage
            * np.sqrt(np.log(n))
            * np.mean(np.clip(values / (threshold * 1.65), 0, 1))
        )
        if coverage >= 0.85 and quality > best:
            count, best = n, quality
    if count is not None:
        return Cuts(np.linspace(0, 1, count + 1)[:, None], "periodic", [])
    return None


def follow(score, x0, slope):
    """A local path with a weak straight-line prior. Follow a groove across interrupted bands."""
    h, w = score.shape
    search = 9
    row = np.arange(h)
    offsets = np.arange(-search, search + 1)
    center = x0 + (row - h * 0.5) * slope
    scan = cv2.remap(
        score,
        (center[:, None] + offsets).astype("f"),
        np.broadcast_to(row[:, None], (h, len(offsets))).astype("f"),
        1,
    )
    local = scan - 0.105 * offsets[None, :] ** 2
    ix = np.arange(len(offsets))
    best = local[0]
    prev = np.zeros_like(local, np.int16)
    for r in range(1, h):
        opts = np.stack([np.r_[-1e3, best[:-1] - 11], best, np.r_[best[1:] - 11, -1e3]])
        move = opts.argmax(0)
        prev[r] = ix + move - 1
        best = opts[move, ix] + local[r]
    path = np.empty(h, int)
    path[-1] = best.argmax()
    for r in range(h - 2, -1, -1):
        path[r] = prev[r + 1, path[r + 1]]
    residual = gaussian_filter1d(offsets[path].astype(float), h * 0.055)
    samples = np.linspace(-0.5, h - 0.5, 13)
    return (
        x0 + 0.5 + (samples - h * 0.5) * slope + np.interp(samples, row, residual)
    ) / w


def split(rgb):
    height, width = rgb.shape[:2]
    h = 436
    w = round(h * width / height)
    if w < 64 or w > 19000:
        raise ValueError("Provide one upright row with a sensible aspect ratio")
    b = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    a = cv2.cvtColor(b.astype("f") / 255, cv2.COLOR_RGB2LAB)
    a = cv2.GaussianBlur(a, (3, 3), 0.65)
    a[:, :, 1:] *= 1.6
    edges = np.linalg.norm(np.diff(a, axis=1), axis=2)
    if grid := regular_grid(np.minimum(edges, 55).mean(0), h):
        return grid
    lum = a[:, :, 0]
    # Dark channels and long chromatic edges both survive noisy gilt and titles.
    dark = np.clip((cv2.GaussianBlur(lum, (87, 1), 12) - lum) * 1.25, 0, 45)
    t = 0.455 * dark
    for j in (2, 4, 8):
        d = np.linalg.norm(a[:, j * 2 :] - a[:, : -j * 2], axis=2)
        t[:, j:-j] += 0.2 * np.minimum(d, 36)
    t[:, 1:] += np.minimum(edges, 39) * 0.66
    y, x = np.mgrid[0:h, :w].astype("f")
    slopes = np.linspace(-0.14, 0.14, 29)

    def score(f):
        sample = cv2.remap(t, x + (y - h * 0.5) * float(f), y, 1)
        return cv2.reduce(np.minimum(sample, 50), 0, cv2.REDUCE_AVG).ravel()

    scores = np.array([score(f) for f in slopes])
    strength = scores.max(axis=0)
    base = np.median(strength)
    mad = np.median(abs(strength - base))
    cut = base + max(2.8, 3.8 * mad)
    cand, _ = find_peaks(strength, distance=22, prominence=1.25)
    tracks = [np.zeros(13), np.ones(13)]
    quality = []
    for i in cand[np.argsort(-strength[cand])]:
        if strength[i] < cut:
            break
        m = slopes[scores[:, i].argmax()]
        track = follow(t + 0.55 * dark, i, m)
        k = np.searchsorted([np.mean(tr) for tr in tracks], np.mean(track))
        if k == 0 or k == len(tracks):
            continue
        if min(np.min(track - tracks[k - 1]), np.min(tracks[k] - track)) * w < 10:
            continue
        tracks.insert(k, track)
        quality.insert(k - 1, round(float((strength[i] - base) / max(0.7, mad)), 2))
    return Cuts(np.array(tracks), "grooves", quality)
