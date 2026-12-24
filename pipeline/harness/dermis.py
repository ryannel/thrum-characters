"""Regional skin detail prior in a registered neutral face chart.

An uncalibrated photograph cannot give absolute pore depths. Here it supplies
candidate sites, coarseness and preferred directions. Sample micron-scale
heights with a deterministic artist-controlled prior, independently of colour.
Shape keys and lighting never resample the distribution.
"""

import numpy as np
from scipy.spatial import Delaunay
import cv2
from base import ramp


def smooth(x, s):
    return cv2.GaussianBlur(x, (0, 0), max(0.4, s))


def scale(x, size):
    return cv2.resize(x, size, interpolation=cv2.INTER_CUBIC)


def openings(points, shape, pitch):
    """Lip tissue and periocular region in an eye-aligned frontal image."""

    def polygon(ids, r):
        m = np.zeros(shape, "f")
        cv2.fillConvexPoly(m, cv2.convexHull(np.rint(points[ids]).astype("i")), 1)
        return smooth(m, r / pitch)

    lips = polygon(
        [
            0,
            37,
            39,
            40,
            185,
            61,
            17,
            84,
            181,
            91,
            146,
            267,
            269,
            270,
            409,
            291,
            314,
            405,
            321,
            375,
        ],
        1.0,
    )
    thin = polygon([33, 70, 55, 133, 117, 118, 119, 120, 121, 130], 5.5) + polygon(
        [263, 300, 285, 362, 346, 347, 348, 349, 350, 359], 5.5
    )
    nose = polygon([6, 1, 98, 60, 2, 290, 327], 4.0)
    return lips, thin.clip(0, 1), nose


def parameters(rgb, points, domain, pitch):
    """Infer statistics from fine-scale variation, suppress pigment contrast."""
    if pitch <= 0 or rgb.shape != (*domain.shape, 3) or points.shape != (478, 2):
        raise ValueError("Check skin material inputs")
    if not (
        np.isfinite(points).all()
        and np.isfinite(rgb).all()
        and np.isfinite(domain).all()
    ):
        raise ValueError("Non-finite skin sample")
    lips, thin, nose = openings(points, domain.shape, pitch)
    col = np.log(np.maximum(21, rgb.astype("f")))
    lum = col @ np.array([0.56, 0.33, 0.11], "f")
    red = col[:, :, 0] - col[:, :, 1]
    soft = smooth(lum, 0.095 / pitch)
    band = smooth(soft, 0.32 / pitch) - soft
    cut = smooth(red, 0.31 / pitch) - smooth(red, 0.095 / pitch)
    colour = ramp(0.022, 0.002, np.abs(cut))
    # Favour achromatic local minima. Never stamp luminance into the height.
    score = np.maximum(0, band) * colour * ramp(0.174, 0.082, abs(band))
    freq = smooth(np.minimum(np.abs(band), 0.04) * (0.4 + 0.6 * colour), 1.7 / pitch)
    rough = ramp(0.0025, 0.016, freq)
    amount = (0.50 + 0.67 * rough + 0.37 * nose) * (1 - 0.70 * thin) * (1 - lips)
    dx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, scale=1 / 8)
    dy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, scale=1 / 8)

    def avg(a):
        return smooth(a, 0.84 / pitch)

    co = avg(dx * dx - dy * dy)
    si = avg(2 * dx * dy)
    direction = 0.5 * np.arctan2(si, co) + np.pi / 2
    certainty = np.hypot(co, si) / (avg(dx * dx + dy * dy) + 0.000014)
    # Typical lip grooves follow the vertical direction in eye coordinates.
    # Require flanking lighter tissue and vertical coherence, not dark colour.
    d = max(1, int(round(0.44 / pitch)))
    proxy = np.minimum(np.roll(soft, d, 1), np.roll(soft, -d, 1)) - soft
    trough = cv2.GaussianBlur(
        ramp(0.001, 0.043, proxy).astype("f"),
        (0, 0),
        0.122 / pitch,
        sigmaY=0.44 / pitch,
    )
    vertical = ramp(0.41, 0.90, np.abs(np.sin(direction)))
    fold = trough * vertical * lips
    # Fade inside the outer vermilion boundary. Adjacent dry skin must not
    # inherit the vertical grooves, even where an edit changes lip fullness.
    body = ramp(0.34, 0.88, lips)
    mouth = (smooth(fold, 0.54 / pitch) - fold) * 0.050 * domain * body
    # Long, thin troughs also survive in the edited face where the original
    # is occluded. Orientation coherence separates them from isolated dots.
    return dict(
        candidates=score,
        amplitude=amount,
        frequency=rough,
        direction=direction,
        coherence=certainty,
        lips=lips,
        mouth=mouth,
    )


def populate(spec, domain, pitch, seed=723, upsample=2):
    """Generate an irregular valley network and anisotropic pits.

    Real detections and procedural candidates compete in a local exclusion
    disk. Edge selection favours co-directional, nearby pairs. Resolve both
    look and amplitude in physical space. No RGB material is produced.
    """
    if pitch <= 0 or upsample not in (1, 2, 3, 4) or domain.ndim != 2:
        raise ValueError("Check output sampling pitch")
    rng = np.random.default_rng(seed)
    h, w = domain.shape
    size = (w * upsample, h * upsample)
    res = pitch / upsample
    g = spec["amplitude"].astype("f")
    p = spec["candidates"].astype("f")
    strong = (p == cv2.dilate(p, np.ones((3, 3), "u1"))) & (p > 0.006)
    candidate = rng.random((h, w), dtype="f")
    rank = (0.4 + 0.6 * strong) * (0.75 + 0.25 * candidate)
    useful = (strong | (candidate > 0.922)) & (g > 0.11) & (domain > 0.18)
    rank *= useful
    k = int(max(1, round(0.31 / pitch))) * 2 + 1
    peaks = (
        cv2.dilate(rank, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) == rank
    ) & useful
    y, x = np.nonzero(peaks)
    ang = spec["direction"][y, x]
    coherence = spec["coherence"][y, x]
    amp = g[y, x] * domain[y, x]
    n = len(x)
    if n < 12:
        raise ValueError("Insufficient supported skin area")
    xy = np.column_stack([x, y]) + rng.uniform(-0.37, 0.37, (n, 2))
    texture = np.zeros(size[::-1], "f")
    sigma = np.clip(
        0.094 + rng.normal(0, 0.026, n) + 0.024 * (amp - 0.48), 0.064, 0.185
    )
    phi = ang + rng.normal(0, 1, n) * (0.68 - 0.48 * coherence)
    radius = sigma * rng.uniform(1, 1.67, n)
    # Individual relief node plus a broader, shallow raised collar.
    z = 0.027 * amp * np.clip(rng.lognormal(-0.18, 0.44, n), 0.32, 2.1)
    centre = (xy + 0.5) * upsample - 0.5
    k = int(np.ceil(0.56 / res))
    offset = np.arange(-k, k + 1)
    col, row = np.meshgrid(offset, offset)
    for start in range(0, n, 768):
        a = slice(start, start + 768)
        cx, cy = centre[a].T[:, :, None, None]
        ix = np.rint(cx).astype("i") + col
        iy = np.rint(cy).astype("i") + row
        ddx = (ix - cx) * res
        ddy = (iy - cy) * res
        cosine = np.cos(phi[a])[:, None, None]
        sine = np.sin(phi[a])[:, None, None]
        u = (ddx * cosine + ddy * sine) / radius[a, None, None]
        v = (ddy * cosine - ddx * sine) / sigma[a, None, None]
        q = u * u + v * v
        value = z[a, None, None] * (0.19 * np.exp(-0.15 * q) - np.exp(-0.54 * q))
        valid = (
            (q < 21) & (iy >= 0) & (iy < h * upsample) & (ix >= 0) & (ix < w * upsample)
        )
        np.add.at(texture, (iy[valid], ix[valid]), value[valid].astype("f"))
    tri = Delaunay(xy).simplices
    edges = np.column_stack([tri.ravel(), np.roll(tri, -1, 1).ravel()])
    edges = edges[edges[:, 0] < edges[:, 1]]
    i, j = edges.T
    vector = (xy[i] - xy[j]) * pitch
    length = np.linalg.norm(vector, axis=1)
    alpha = np.arctan2(vector[:, 1], vector[:, 0])

    def aligned(idx):
        return coherence[idx] * np.cos(2 * (alpha - ang[idx]))

    selected = rng.random(len(length)) < (
        0.28 + 0.33 * (aligned(i) + aligned(j))
    ) * ramp(1.05, 0.58, length)
    i, j = i[selected], j[selected]
    web = np.zeros_like(texture)
    ends = centre[np.c_[i, j]]
    midpoint = ends.mean(1) + rng.normal(0, 0.048 / res, (len(i), 2))
    paths = np.rint(np.stack([ends[:, 0], midpoint, ends[:, 1]], 1) * 16).astype("i")
    for path, gain in zip(
        paths, np.minimum(amp[i], amp[j]) * rng.uniform(0.23, 1, len(i))
    ):
        cv2.polylines(web, [path], False, float(gain), thickness=1, shift=4)
    network = (smooth(web, 0.24 / res) - smooth(web, 0.075 / res)) * (0.00132 / res)
    # A finer surface grain correlated over a material distance, rather than
    # additive grey noise. The difference of kernels suppresses low frequencies.
    grain = rng.standard_normal(texture.shape, dtype="f")
    grain = smooth(grain, 0.074 / res) - smooth(grain, 0.157 / res)
    grain *= 0.0021 / max(1e-7, float(grain.std()))
    interior = scale(domain, size).clip(0, 1)
    layer = texture + network + grain * scale((0.48 + 0.65 * g).astype("f"), size)
    layer = layer * interior
    return layer.astype("f"), dict(
        sites=n,
        anchored=int(strong[y, x].sum()),
        links=len(i),
        pitch_mm=res,
        seed=seed,
        rms_um=float(1000 * np.sqrt(np.mean(layer[interior > 0.5] ** 2))),
    )


def labial_chart(p, contours, rings):
    """Align the material between dry lip, lip seal and outer vermilion.

    Use smooth fractions down the template columns. Neither corner is
    extrapolated into the cheek and the throat of the mouth stays uncharted.
    """
    if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
        raise ValueError("Check projected points")
    new = p.copy()

    def line(key, x):
        a = contours[key]
        order = np.argsort(a[:, 0])
        return np.interp(x, a[order, 0], a[order, 1])

    for ids in rings:
        middle = ids[2, 0]
        corner = ids[2, 11]
        width = p[corner, 0] - p[middle, 0]
        if abs(width) < 8:
            raise ValueError("Collapsed mouth projection")
        for cols, tissue, key in [
            (np.arange(10), 6.6, "upper"),
            (np.arange(19, 12, -1), 5.65, "lower"),
        ]:
            x = p[ids[3, cols], 0]
            seam = line("seam", x)
            lip = line(key, x)
            along = np.abs((x - p[middle, 0]) / width)
            # Tighten towards the middle of the photographed groove band
            # before fading out. Retain the seam-to-skin orientation.
            for j in range(3, 10):
                selected = ids[j, cols]
                ratio = (j - 3) / (tissue - 3)
                desired = seam + ratio * (lip - seam)
                prior = p[selected, 1]
                gain = ramp(0.94, 0.57, along) * ramp(9.0, 6.7, j)
                new[selected, 1] = prior + gain * np.clip(desired - prior, -6.0, 6.0)
    return new
