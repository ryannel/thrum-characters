"""Neutral geometry inspection in millimetres. No albedo or projected normals."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from scipy.spatial.transform import Rotation
from base import unit
from raster import raster, interp


def font(size, bold=False):
    for path in (
        "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans"
        + ("-Bold" if bold else "")
        + ".ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def mat(yaw=0, pitch=0, roll=0):
    return (
        Rotation.from_euler("yxz", [yaw, pitch, roll], degrees=True)
        .as_matrix()
        .astype("f")
    )


def surface_normals(v, t):
    a, b, c = v[t].transpose(1, 0, 2)
    nn = np.cross(b - a, c - a)
    return unit(
        np.column_stack(
            [
                np.bincount(t.ravel(), weights=d.repeat(3), minlength=len(v))
                for d in nn.T
            ]
        )
    ).astype("f")


def buffer(v, t, focus, span=280, size=(560, 620), yaw=-26, pitch=-4, roll=0, n=None):
    R = mat(yaw, pitch, roll)
    a = (np.asarray(v, "f") - np.asarray(focus, "f")) @ R.T
    w, h = size
    k = h / span
    p = a * [k, -k, 1] + [(w - 1) / 2, (h - 1) / 2, 0]
    hit, bar, z = raster(p, t, w, h)
    if n is None:
        n = surface_normals(a, t)
    else:
        n = n @ R.T
    normal = unit(interp(n, t, hit, bar)).astype("f")
    normal[hit < 0] = 0
    return hit, bar, z, normal, k


def image(buf, light=-44, up=29, base=None, ao=True):
    hit, bar, z, normal, k = buf
    ok = hit >= 0
    ny = normal[:, :, 1]
    nz = normal[:, :, 2]
    h, w = z.shape
    L = mat(light, -up)[:, 2].copy()
    D = np.maximum(0, (normal @ L + 0.06) / 1.06)
    rim = np.maximum(0, normal @ unit(np.float32([0.62, 0.45, -0.66])))
    back = np.maximum(0, normal @ unit(np.float32([-0.52, 0.4, -0.78])))
    occ = 1.0
    if ao:
        fog = 0
        for radius, factor in [(0.75, 0.24), (2.5, 0.30), (8, 0.29), (22, 0.17)]:
            pix = np.clip(k * radius, 0.75, 56)
            zz = np.where(ok, z, 0)
            mean = cv2.GaussianBlur(zz, (0, 0), pix)
            mass = cv2.GaussianBlur(ok.astype("f"), (0, 0), pix)
            dis = (mean / np.maximum(0.05, mass) - z) * np.maximum(0.3, nz) / (pix / k)
            fog = fog + np.clip(dis - 0.025, 0, 1.8) * factor * np.clip(
                mass * 1.6 - 0.6, 0, 1
            )
        occ = np.exp(-fog * 1.9)
    spec = np.maximum(0, normal @ unit(L + [0, 0, 1])) ** 36
    brightness = (
        (0.121 + 0.067 * ny + 0.034 * nz + 0.583 * D) + 0.63 * rim**2 + 0.42 * back**2
    ) * occ
    if base is None:
        base = np.float32([0.866, 0.822, 0.752])
    value = brightness[..., None] * base + 0.067 * (occ * spec)[..., None]
    col = np.clip(255 * np.maximum(value, 0) ** 0.46, 0, 255)
    b = np.linspace(0.05, 0.014, h, dtype="f")[:, None, None] * np.array(
        [0.59, 0.78, 1.0]
    )
    col = np.where(ok[:, :, None], col, b**0.455 * 255)
    return Image.fromarray(col.astype("u1"))


def render(v, t, focus, light=-44, up=29, base=None, **kw):
    return image(buffer(v, t, focus, **kw), light, up, base)


def board(rows, labels=None, title=None):
    w, h = rows[0][0].size
    gap = 5
    header = 65 if title else 0
    f = 44 if labels else 0
    dest = Image.new(
        "RGB",
        (len(rows[0]) * (w + gap) - gap, header + len(rows) * (h + gap) + f),
        (21, 30, 37),
    )
    draw = ImageDraw.Draw(dest)
    if title:
        draw.text((18, 17), title, font=font(27, True), fill="white")
    for j, row in enumerate(rows):
        for i, item in enumerate(row):
            dest.paste(item, (i * (w + gap), header + j * (h + gap)))
    if labels:
        for i, label in enumerate(labels):
            draw.text(
                (i * (w + gap) + 13, dest.height - f + 6),
                label,
                font=font(21, True),
                fill="#d0dfdf",
            )
    return dest


def save(im, path, w=1480):
    if im.width > w:
        im.thumbnail((w, 8192), Image.Resampling.LANCZOS)
    im.save(path, quality=94, subsampling=0)
