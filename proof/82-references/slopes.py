"""Estimate camera-space normals from a single near-bright range field.

These slopes cannot reveal any structure absent from the source depth. Use
an uncertainty flag at boundaries, depth jumps and unreliable depth regions.
"""

import io
import cv2
import numpy as np
from PIL import Image
from measure import cell
from sculpt.store import atomic

VERSION = "local-plane-v1"


def estimate(z, valid, scale, radius):
    """Fit slopes in each image direction with centre-pixel range gating.

    z in metres, scale in pixels per metre. Sample only adjacent connected
    ranges. Stop walking an axis at an occlusion, invalid pixel or crop edge.
    """
    if not valid.any() or scale <= 0 or radius < 1:
        raise ValueError("Missing range information")
    z = np.where(valid, z, 0).astype("f")
    if not np.isfinite(z).all():
        raise ValueError("Invalid depth")
    derivatives = []
    uncertain = ~valid
    for axis in (1, 0):
        weight = np.ones_like(z)
        sx, sy, sxx, sxy = [np.zeros_like(z) for _ in range(4)]
        for direction in (-1, 1):
            ok = valid.copy()
            last = z
            for i in range(1, radius + 1):
                dx = i * direction
                neighbor = np.roll(z, -dx, axis)
                ok &= np.roll(valid, -dx, axis)
                # Suppress the jump from the visible hand to a distant torso.
                ok &= np.abs(neighbor - last) < max(0.014, 5 / scale)
                border = slice(-i, None) if direction > 0 else slice(0, i)
                if axis:
                    ok[:, border] = False
                else:
                    ok[border, :] = False
                if i <= 2:
                    uncertain |= ~ok
                w = ok.astype("f") * float(np.exp(-1.5 * (i / radius) ** 2))
                weight += w
                sx += w * dx
                sy += w * (neighbor - z)
                sxx += w * dx * dx
                sxy += w * dx * (neighbor - z)
                last = neighbor
        den = weight * sxx - sx * sx
        uncertain |= den < 1
        slope = (weight * sxy - sx * sy) / np.maximum(den, 1e-5)
        # Average nearby estimates within the same depth layer.
        reliable = valid.astype("f")
        smooth = cv2.GaussianBlur(slope * reliable, (3, 3), 0.75)
        support = cv2.GaussianBlur(reliable, (3, 3), 0.75)
        derivatives.append(
            np.where(uncertain, slope, smooth / np.maximum(support, 0.01)) * scale
        )
    dx, dy = derivatives
    n = np.stack([-dx, dy, np.ones_like(z)], 2)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    n[~valid] = 0
    return n, uncertain


def encode(n, valid):
    result = (
        np.rint(127.5 * (1 + n * np.array([-1, 1, 1], "f")))
        .clip(0, 255)
        .astype("uint8")
    )
    result[~valid] = 0
    return result


def tile(raw, height):
    gray = raw.astype("f").mean(2)
    valid = gray > 8
    yy = np.nonzero(valid)[0]
    if not len(yy):
        raise ValueError("Empty depth tile")
    scale = np.ptp(yy) / height
    n, _ = estimate((gray - 128) / 224, valid, scale, max(3, round(0.006 * scale)))
    return encode(n, valid)


def derive(src, target, grid, height):
    with Image.open(src) as depth:
        result = Image.new("RGB", depth.size)
        for i in range(grid[0] * grid[1]):
            crop = cell(depth, i, grid)
            raw = np.asarray(depth.crop(crop).convert("RGB"))
            result.paste(Image.fromarray(tile(raw, height)), crop)
    buf = io.BytesIO()
    result.save(buf, format="PNG", compress_level=2)
    atomic(target, buf.getvalue())
