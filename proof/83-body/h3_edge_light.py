"""Locate a dark rim for visual review using only the front photograph.

A large value describes local image contrast. Shadows, colour fade and a real
crease can all produce it. It cannot certify a camera, a map or an approval.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes

from h3_colour import pigment
from h3_cover_review import regions
from h3_metrics import masks, boundary_indices

DARK = 16.0
MIN_SAMPLES = 30


def scan(rgb):
    """Measure encoded brightness outside the upper cover and waist only.

    Use the same perpendicular sampling locations as the stored map review.
    Bounds and support come from the colour image. Keep the two lower
    creases out of the shortcut since contacts are expected there.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected 8-bit RGB")
    body = binary_fill_holes(masks(rgb)[0])
    blue = pigment(rgb)
    parts = regions(blue, continuous=True)
    for name in ("Left", "Right", "Upper", "Waist"):
        if name not in parts:
            continue
        indices = boundary_indices(blue, body, parts[name])
        if indices is None:
            continue
        y, x, i, j = indices
        outside = rgb[i[:3], j[:3]].astype(float)
        # Omit blue and ambiguous transition samples. This may leave no advice.
        use = (outside[:,:,0]-outside[:,:,2] > 12).all(axis=0)
        if use.sum() < MIN_SAMPLES:
            continue
        far, middle, near = outside[:,use] @ [.2126, .7152, .0722]
        yield name, (y[use], x[use], i[:,use], j[:,use]), 2*middle-far-near


def hint(rgb, box):
    """Return one representative point, or nothing if the evidence is limited."""
    try:
        parts = list(scan(rgb))
    except ValueError:
        # A single piece or a different colour still has to be reviewed by eye.
        return None
    choices = []
    left, top, right, bottom = box
    for name, (y, x, _, _), deficit in parts:
        dark = deficit >= DARK
        if dark.sum() < MIN_SAMPLES or dark.mean() < .25:
            continue
        # Prefer an actual measurement near the middle of the affected area.
        # The centroid of curved arcs can land far inside the cover.
        a, b = x[dark], y[dark]
        best = np.argmin(np.hypot(a-np.median(a), b-np.median(b)))
        u = left+(a[best]+.5)*(right-left)/rgb.shape[1]
        v = top+(b[best]+.5)*(bottom-top)/rgb.shape[0]
        choices.append(dict(part=name, count=len(dark), dark=int(dark.sum()),
                            pixel=[int(round(u)),int(round(v))]))
    return max(choices, key=lambda a:a["dark"]/a["count"], default=None)


def inspect(report, path, frame, window, href):
    """An optional shortcut outside the signed record. Never read geometry to pick an edge."""
    box = window["box"]
    with Image.open(path) as original:
        rgb = original.crop(box).convert("RGB").resize(tuple(window["size"]), Image.Resampling.LANCZOS)
    focus = hint(np.asarray(rgb), box)
    if not focus:
        return
    # Match the shared viewer's Fit framing. Both frames refer to the same image.
    u, v = focus["pixel"]
    a, b, w, h = frame["box"]
    span = h*1.08
    x, y = round(float((u-a-w/2)/span),7), round(float((v-b-h/2)/span),7)
    state = dict(region="Fit", l="colour", x=x, y=y, X=x, Y=y, z=12, Z=12)
    if "nearNormal" in frame["images"]:
        state.update(r="nearNormal")
    else:
        state.update(r="colour", x=0, y=0, z=1, free=1)
    report["links"]["Photo rim"] = href(report["key"], "Front", **state)
    report["rim"] = focus
