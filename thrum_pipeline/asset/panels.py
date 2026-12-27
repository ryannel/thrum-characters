"""An orthographic material study drives a reusable repeat, a height field and a finish."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from ..receipts import atomic_write_json, sha256_file
from ..buildings.city.relief.seams import split
from ..buildings.city.detail.library import emit
from .capture import read


def inverse(path, image):
    # The optional depth estimator has a versioned offline cache. Bind it to these exact pixels.
    data = read(path.parent / "source.json")
    if data["key"]["image"] != sha256_file(image) or data[
        "depth_sha256"
    ] != sha256_file(path):
        raise ValueError("Depth map or image changed")
    result = np.load(path, allow_pickle=False)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError("Expected finite scalar depth")
    return result


def shape_support(height):
    """Test local convexity, without converting arbitrary model units to millimetres."""
    if height is None:
        return dict(used=False, reason="no field")
    from scipy.stats import median_abs_deviation

    h, w = height.shape
    # Ignore the gutter and remove a different tilt and bias on every scanline.
    d = cv2.resize(height, (39, 61), interpolation=cv2.INTER_AREA)[3:-3, 3:-3]
    u = np.linspace(0, 1, d.shape[1])
    v = (
        d
        - (1 - u) * d[:, :2].mean(1, keepdims=True)
        - u * d[:, -2:].mean(1, keepdims=True)
    )
    mid = v[:, 12:21].mean(1)
    # Normalize by each local span. A constant field has zero information.
    av = np.median(v, axis=0)
    ref = np.sqrt(1 - (0.744 * (2 * u - 1)) ** 2)
    corr = float(np.corrcoef(av, ref)[0, 1]) if np.std(av) > 1e-6 else 0
    above = float(np.mean(mid > 0))
    ratio = float(np.median(mid) / (median_abs_deviation(mid) + 1e-5))
    used = bool(corr > 0.77 and above > 0.83 and ratio > 2.2)
    return dict(
        used=used,
        correlation=round(corr, 4),
        positive_fraction=round(above, 4),
        signal_mad=round(ratio, 3),
        shape=[round(float(t), 4) for t in (av - av.min()) / max(np.ptp(av), 1e-7)]
        if used
        else [],
    )


def bands(chip):
    """Look for long highlight-and-shadow pairs on a leather binding.

    These are proposals, not measured profiles. Thin uninterrupted printed rules can fool this.
    """
    g = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.resize(g, (60, 512), interpolation=cv2.INTER_AREA)[:, 9:-9]
    line = np.median(g, axis=1)
    delta = gaussian_filter1d(line, 1.9) - gaussian_filter1d(line, 9)
    f = np.maximum(0, (np.roll(delta, 3) - np.roll(delta, -3)))
    f[:26] = f[-26:] = 0
    peaks, _ = find_peaks(
        f, prominence=max(14, np.percentile(f, 90) * 1.3), distance=43
    )
    if len(peaks) < 2:
        return []
    out = []
    for i in peaks:
        if np.mean(g[i - 4 : i].mean(0) > g[i + 1 : i + 5].mean(0) + 8) > 0.76:
            out.append(round(1 - i / 512, 5))
    return sorted(out) if len(out) >= 2 else []


def material(rgb, scale, *, fabric=False, field=None):
    """Bounded microstructure only. Keep the macro shape in the mesh."""
    img = rgb.astype("f") / 255
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    soft = cv2.GaussianBlur(gray, (0, 0), 1.2)
    detail = gray - soft
    # A fibre or a chased edge has limited relief even when the ink is black.
    small = 0.000060 if fabric else 0.000037
    metric = np.tanh(detail * 7) * small
    if fabric:
        # A low raised profile on high-chroma stitches. Do not inflate outlines of printed motifs.
        chroma = img.max(2) - img.min(2)
        metric += np.minimum(0.00033, cv2.GaussianBlur(chroma, (0, 0), 2.6) * 0.00057)
        rough = np.clip(0.837 + detail * 0.36, 0.58, 0.956)
        metal = np.zeros_like(detail)
        colour = img
    else:
        # Trim a broad across-spine gradient. This is a conservative light correction.
        shade = np.percentile(soft, 50, axis=0)
        shade = gaussian_filter1d(shade, gray.shape[1] * 0.129)
        gain = np.clip((np.median(shade) + 0.06) / (shade + 0.06), 0.82, 1.33)
        colour = img * gain[None, :, None]
        gold = np.clip((img[:, :, 2] - img[:, :, 0] - 0.068) * 4, 0, 1) * np.clip(
            (gray - 0.37) * 3.1, 0, 1
        )
        rough = np.clip(0.606 + detail * 0.39 - 0.27 * gold, 0.25, 0.83)
        metal = gold * 0.65
        if field is not None:
            # Remove the camera plane and broad cylinder. Keep a little local residual only.
            residual = field - cv2.GaussianBlur(
                field, (0, 0), max(3, gray.shape[1] * 0.044)
            )
            limit = max(1e-5, np.percentile(abs(residual), 95))
            metric += np.clip(residual / limit, -1, 1) * 0.000089
    # +X to the right, +Y towards image top. Array row number grows downwards.
    dy, dx = np.gradient(metric, scale)
    vec = np.stack([-dx, dy, np.ones_like(dy)], axis=2)
    vec /= np.linalg.norm(vec, axis=2, keepdims=True)
    # cv2 emits BGR for albedo, tangent normals and ORM.
    orm = np.stack([metal, rough, np.ones_like(metal)], axis=2)
    return [
        np.rint(a.clip(0, 1) * 255).astype(np.uint8)
        for a in (colour, 0.5 + 0.5 * vec[:, :, ::-1], orm)
    ]


def bind(source, out, depth=None):
    image = cv2.imread(str(source))
    cuts = split(image[:, :, ::-1])
    if not 2 <= cuts.count <= 64:
        raise ValueError("Need one close upright row of clearly separated spines")
    raw = inverse(depth, source) if depth else None
    h, w = image.shape[:2]
    side = min(1536, h)
    yy = (np.arange(side, dtype="f") + 0.5)[:, None] / side
    lines = cuts.at(yy)
    result = []
    records = []
    offset = 0
    pad = 5
    for i, (lo, hi) in enumerate(zip(lines, lines[1:])):
        ratio = float(np.median(hi - lo) * w / h)
        span = max(40, round(ratio * side))
        u = (np.arange(span, dtype="f") + 0.5)[None, :] / span
        x = (lo + (0.022 + 0.956 * u) * (hi - lo)) * w - 0.5
        y = np.broadcast_to(yy * h - 0.5, x.shape)

        def extract(img):
            return cv2.remap(
                img,
                x.astype("f"),
                y.astype("f"),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

        chip = extract(image)
        z = extract(raw) if raw is not None else None
        support = shape_support(z)
        channels = material(chip, 0.233 / side, field=z if support["used"] else None)
        result.append(
            [
                cv2.copyMakeBorder(a, 0, 0, pad, pad, cv2.BORDER_REPLICATE)
                for a in channels
            ]
        )
        records.append(
            dict(
                px=[offset + pad, offset + span + pad],
                ratio=round(ratio, 5),
                ribs=bands(chip),
                depth=support,
            )
        )
        offset += span + 2 * pad
    for rec in records:
        rec["u"] = [v / offset for v in rec["px"]]
    for key, imgs in zip("CNM", zip(*result)):
        emit(out, "Bindings_" + key, np.hstack(imgs), 96)
    catalog = dict(
        source=sha256_file(source),
        depth=sha256_file(depth) if depth else None,
        cuts=cuts.summary(),
        pieces=records,
        construction="Fit upright seams and the visible print. Convex sections, hidden boards and paper are construction rules.",
    )
    atomic_write_json(out / "bindings.json", catalog)
    return catalog


def weave(source, out):
    img = cv2.imread(str(source))
    size = img.shape[:2]
    if not 0.77 <= size[0] / size[1] <= 1.3:
        raise ValueError("Use a roughly square textile swatch for a cushion panel")
    side = min(1536, max(size))
    img = cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)
    for k, data in zip("CNM", material(img, 0.426 / side, fabric=True)):
        emit(out, "Textile_" + k, data, 96)
    info = dict(
        source=sha256_file(source),
        size=side,
        construction="Flat textile study. Fabric relief, seams, silhouette and stuffing are inferred.",
    )
    atomic_write_json(out / "textile.json", info)
    return info
