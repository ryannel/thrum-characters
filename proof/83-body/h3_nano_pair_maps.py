"""Verify, measure and publish one saved Nano Banana sheet without inference."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlencode

import cv2
import numpy as np
from PIL import Image

import h3_nano_pair as nano
from h3_colour import exclude, pigment
from h3_outline import silhouette, outline_error
from h3_front_maps import MIRROR, obj_mask, resize, interior, distribution
from h3_publish import bank, URL
from h3_cover_review import chords, unit

SIGNED = "e1500060353774322cdf16159c74497290ba22641c4b762b8ea0773cd5b08303"
LEVELS_PER_M = 448.0
HEIGHT_M = 1.71
COMMON = (682, 1023)
REVIEW = "676fba74c41cf8e3a61a1b7f5e2063e01eea42b217b8362d41e2b234afed7aa5"


def split(sheet):
    """Keep both halves pixel-exact, including any registration errors."""
    h, w = sheet.shape[:2]
    if (sheet.dtype != np.uint8 or sheet.shape != (h, w, 3) or w % 2
            or min(h, w) < 3 or 3*w != 4*h):
        raise ValueError("Check the two-panel layout and RGB encoding")
    return sheet[:, :w//2], sheet[:, w//2:]


def overlap(a, b):
    if (a.dtype != bool or b.dtype != bool or a.shape != b.shape
            or not a.any() or not b.any()):
        raise ValueError("Expected registered masks")
    return dict(iou=round(float((a & b).sum() / (a | b).sum()), 7),
                missing=int((b & ~a).sum()), outside=int((a & ~b).sum()),
                **outline_error(a, b))


def lengths(n):
    """Before any normalization, check whether these RGBs encode unit vectors."""
    size = np.linalg.norm(n, axis=1)
    if not len(size) or not np.isfinite(size).all():
        raise ValueError("No verifiable normals")
    return dict(count=len(size), median=round(float(np.median(size)), 5),
                outside10=int((np.abs(size - 1) > .1).sum()), away=int((n[:, 2] < 0).sum()))


def slopes(z, y, x, scale, radius=1, *, triangle=False):
    """Near is brighter, image rows point down and camera Y points up."""
    if (not np.issubdtype(z.dtype, np.floating) or not np.isfinite(scale) or scale <= 0
            or radius < 1 or not len(x) or y.shape != x.shape
            or min(y.min(), x.min(), len(z)-1-y.max(), z.shape[1]-1-x.max()) < radius):
        raise ValueError("Check native slope neighbourhood")
    dx, dy = z[y, x+radius], z[y+radius, x]
    if triangle:
        dx, dy = dx - z[y, x], dy - z[y, x]
    else:
        dx, dy = dx - z[y, x-radius], dy - z[y-radius, x]
        scale *= .5
    ratio = scale / radius
    n = np.column_stack((-dx * ratio, dy * ratio, np.ones_like(dx)))
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def directions(n, v):
    """Angles alone normalize the returned normals. Preserve vector lengths separately."""
    size = np.linalg.norm(n, axis=1, keepdims=True)
    if n.shape != v.shape or not len(n) or (size < 1e-8).any():
        raise ValueError("Missing or unregistered direction")
    a = n / size
    dot = (a*v).sum(axis=1)
    return distribution(np.degrees(np.arccos(np.clip(dot, -1, 1))))


def area(x):
    """Full-frame area means, including fractional contributions at the edges."""
    return cv2.resize(x.astype("f", copy=False), COMMON, interpolation=cv2.INTER_AREA)


def agreement(z, y, x, axes, scale, radius):
    return dict(length=lengths(axes), centred=directions(axes, slopes(z, y, x, scale)),
                triangle=directions(axes, slopes(z, y, x, scale, triangle=True)),
                radius=radius, wider=directions(axes, slopes(z, y, x, scale, radius)))


def common_grid(z, axes, valid, rgb):
    """Score common 682 × 1,023 fields against the same 1,364 × 2,046 photograph.

    z in metres, positive toward camera. Axes point right, up, toward. All
    inputs on the same full frame. Do not mask away a failed normal length.
    """
    if (z.shape != COMMON[::-1] or axes.shape != (*z.shape, 3) or valid.shape != z.shape
            or valid.dtype != bool or rgb.shape != (2046, 1364, 3)
            or not np.isfinite(z[valid]).all() or not np.isfinite(axes[valid]).all()
            or not np.issubdtype(z.dtype, np.floating)):
        raise ValueError("Check common-grid camera and field support")
    ref = silhouette(rgb)
    scale = float(np.ptp(np.nonzero(ref)[0]) * len(z) / (len(ref) * HEIGHT_M))
    radius = max(2, round(.008 * scale))
    body = valid & resize(ref, z.shape)
    safe = interior(body, radius)
    core = interior(ref, 8)
    report = dict(size=list(COMMON), pxPerM=round(scale, 3))
    for label, region in (("coverage", pigment(rgb)), ("clear", ~exclude(rgb))):
        available = resize(core & region, z.shape)
        y, x = np.nonzero(safe & available)
        report[label] = dict(excluded=int(available.sum())-len(y),
                             **agreement(z, y, x, axes[y, x], scale, radius))
    report["edges"] = chords(unit(axes), z, resize(pigment(rgb), z.shape), body)
    return report


def measure(depth, normal, rgb, *, render=True):
    if depth.shape != normal.shape or depth.dtype != np.uint8 or normal.dtype != np.uint8:
        raise ValueError("Expected two original RGB panels")
    ref = silhouette(rgb)
    shape = depth.shape[:2]
    scale = float(np.ptp(np.nonzero(ref)[0]) * len(depth) / (len(ref) * HEIGHT_M))
    md, mn = obj_mask(depth, 12), obj_mask(normal, 32)
    d, n = resize(md, ref.shape), resize(mn, ref.shape)
    report = dict(panel=list(shape[::-1]), registration=list(ref.shape[::-1]),
                  depth=overlap(d, ref), normal=overlap(n, ref), pair=overlap(d, n),
                  pxPerM=round(scale, 3), mmPerLevel=round(1000/LEVELS_PER_M, 5))
    # Match the earlier length test on the 1,364 × 2,046 registered colour grid.
    # Bilinear interpolation applies to the signed components, before normalization.
    raw = resize(normal.astype("f"), ref.shape) / 127.5 - 1
    core = interior(ref, 8)
    ink, clear = core & pigment(rgb), core & ~exclude(rgb)
    for label, region in (("coverage", ink), ("clear", clear)):
        report[label] = lengths(raw[region])
    # No interpolation of either map for the actual mutual consistency test.
    # The wider chord is a diagnostic for the effect of 8-bit depth quantization.
    radius = max(2, round(.008 * scale))
    z = depth.mean(axis=2, dtype=np.float32) / LEVELS_PER_M
    small = np.dstack([area(normal[:, :, i]) for i in range(3)])
    # Exclude a common-grid pixel if any input sample was background.
    report["common"] = common_grid(area(z), (small / 127.5 - 1) * MIRROR, area(~(md & mn)) == 0, rgb)
    safe = interior(md & mn, radius)
    for label, region in (("coverage", ink), ("clear", clear)):
        available = resize(region, shape)
        y, x = np.nonzero(safe & available)
        axes = (normal[y, x].astype("f") / 127.5 - 1) * MIRROR
        gray = depth[y, x]
        report[label]["native"] = dict(
            excluded=int(available.sum())-len(y),
            nonGray=int((np.ptp(gray, axis=1) > 0).sum()),
            p95Chroma=int(np.percentile(np.ptp(gray, axis=1), 95)),
            greenLevels=int(np.unique(gray[:, 1]).size),
            **agreement(z, y, x, axes, scale, radius))
    if not render:
        return report, None
    # Render one visualization for the native grid. Never substitute it for the return.
    slope = np.zeros_like(normal)
    y, x = np.nonzero(interior(md, 1))
    v = slopes(z, y, x, scale)
    slope[y, x] = ((v * MIRROR + 1) * 127.5).round().clip(0, 255).astype("uint8")
    return report, slope


def links(key, scale):
    def link(l, r, region="Fit", **args):
        state = dict(a=key, b=key, u="Front", v="Front", l=l, r=r, region=region, **args)
        return URL + "&" + urlencode(state)

    native = dict(native=1, z=scale, Z=scale)
    return dict(sheet=link("depth", "normal"),
                face=link("depth", "normal", "Face", **native),
                slopes=link("slope", "normal", "Face", **native),
                hand=link("colour", "normal", "Hand", **native),
                cover=link("colour", "normal", "Torso", **native, x=-.15, X=-.15, y=-.19, Y=-.19,
                           on="b", mx=2520, my=2475, note="The cover edge interrupts the normal field."))


def publish(*, check=False):
    receipt = nano.results()
    if receipt["status"] != "received":
        raise ValueError("No map returned. Retain the original receipt.")
    source = nano.read(nano.HERE / "feather-evidence.json")
    if source["photo"] != nano.PHOTO or source["inputs"]["signed.png"] != nano.DESIGN:
        raise ValueError("Check feather48 camera framing")
    cache = bank.Cache(bank.BANK, False)
    with Image.open(nano.SOURCE) as image:
        size = list(image.size)
        working = image.convert("RGB").resize((1364, 2046), Image.Resampling.LANCZOS)
        rgb = np.asarray(working)
        thumb = working.copy()
        thumb.thumbnail((150, 150))
    with Image.open(nano.BANK / "sheet/image.png") as image:
        depth, normal = split(np.asarray(image))
    stats, slope = measure(depth, normal, rgb)
    images = dict(colour=cache.blob(nano.SOURCE.read_bytes(), "png"), depth=bank.image(cache, depth),
                  normal=bank.image(cache, normal), slope=bank.image(cache, slope))
    if images["colour"] != nano.PHOTO + ".png":
        raise ValueError("Changed source image")
    if check:
        for layer, raw in (("depth", depth), ("normal", normal)):
            with Image.open(bank.REVIEW / images[layer]) as copy:
                if not np.array_equal(raw, np.asarray(copy)):
                    raise ValueError("Viewer copy differs from raw sheet " + layer)
    metrics = source["metrics"]
    score = stats["clear"]["native"]["centred"]
    note = (f"The two outlines overlap by {100*stats['pair']['iou']:.2f}%. The covers leave flat circles. "
            f"On clear areas, depth slopes differ from the normals by a median {score['median']:.2f}° "
            f"at full resolution and {stats['common']['clear']['centred']['median']:.2f}° "
            "at 1,023 rows. Reject for geometry.")
    frame = dict(job="feather48", source=nano.PHOTO, graph=receipt["plan"], maps=receipt["sha256"],
                 study=dict(view="front", angle=[0, 0], source="feather48", seed=12345,
                            sampler="Nano Banana 3", prompt=nano.PROMPT, guides=["feather48 · JPEG q96 4:4:4"]),
                 images=images, thumb=bank.image(cache, np.asarray(thumb)), size=size, crop=[0, 0, *size],
                 box=metrics["box"], poseTargets=metrics["targets"], focusEyes=metrics["ruler"],
                 seconds=receipt["seconds"], note=note)
    report = dict(name="orla", role="h3-nano-pair", kind="body", h3Study="Nano Banana 3 · One sheet",
                  geometryStudy=dict(method="Nano Banana 3", signed=SIGNED, colour=nano.PHOTO),
                  views=["Front"], frames=dict(Front=frame), inputs=dict(seed=12345, design=nano.DESIGN),
                  stats=stats, receipt=receipt, finding=note)
    key = Path(cache.blob(bank.encode(report), "json")).stem
    return dict(review=key, links=links(key, depth.shape[1]/size[0]), images=images, stats=stats, receipt=receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result = publish(check=args.check)
    if args.check and result["review"] != REVIEW:
        raise ValueError("Changed one-sheet measurements or viewer assets")
    bank.atomic(nano.BANK / "review.json", bank.encode(result))
    print(json.dumps(result, indent=2))
