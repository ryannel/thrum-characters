"""Explicit shape hypotheses for the three trials. Never imported by the shared core.

Every hook returns a signed field (positive inside) and a part tag volume.
Only the supplied regions get nonzero tags, including added or cut boundaries.
"""

import cv2
import numpy as np
from scipy import ndimage
from sculpt.hull import distances


def row_spans(o, y):
    i = round(o.camera.offset[1] - o.camera.scale * y)
    row = o.foreground[i]
    edges = np.where(np.diff(np.r_[False, row, False]))[0]
    return (edges - 0.5 - o.camera.offset[0]) / o.camera.scale


def arms(views, recipe):
    """Standing low A only. One elliptical section per isolated forearm per row."""
    front, side = views[0], views[2]
    cfg = recipe["priors"]["arms"]

    def apply(axes, field):
        x, y, z = axes
        tags = np.zeros_like(field, dtype=np.uint8)
        prior_centres = []
        indices = []
        for i, height in enumerate(y.ravel()):
            if not cfg["bottom"] <= height <= cfg["top"]:
                continue
            row = round(side.camera.offset[1] - height * side.camera.scale)
            observed = side.z[row]
            ok = side.valid[row]
            samples = np.flatnonzero(ok & (observed >= 0.8 * observed[ok].max()))
            prior_centres.append(
                (side.camera.offset[0] - samples.mean()) / side.camera.scale
            )
            indices.append(i)
        centres = ndimage.gaussian_filter1d(prior_centres, 1.3)
        for i, centre in zip(indices, centres, strict=True):
            height = float(y[0, i, 0])
            spans = row_spans(front, height)
            # Ignore internal finger gaps. Below the wrist the one-disk
            # assumption intentionally fuses fingers, a visible failure.
            limit = np.interp(
                height, [-0.16, 0.06, 0.22, 0.33, 0.41], [0.26, 0.24, 0.17, 0.154, 0.14]
            )
            for sign in (-1, 1):
                edges = sign * spans[sign * spans > limit]
                if not len(edges):
                    continue
                outer = edges.max()
                inner = edges.min() if len(edges) > 1 else max(limit, outer - 0.09)
                width = (outer - inner) * 0.5
                if width < 0.003:
                    continue
                lateral = sign * x[:, 0, :]
                d = width - np.hypot(
                    lateral - (outer + inner) * 0.5,
                    (z[:, 0, :] - centre) / cfg["ratio"],
                )
                # End the replacement at the shoulder. Keep the central mass.
                blend = np.clip((cfg["top"] - height) / 0.06, 0, 1)
                region = lateral >= limit
                joint = np.maximum(field[:, i, :], d)
                field[:, i, :] = np.where(
                    region, blend * d + (1 - blend) * joint, field[:, i, :]
                )
                tags[:, i, :] = (
                    np.where(region, 1 if sign > 0 else 2, 0) + tags[:, i, :]
                )
        return field, tags

    return apply


def planes(views, recipe):
    """Measure aligned extents. Interpret darker patches on the front and rear as rebates."""
    front, side, rear = views[0], views[2], views[4]
    cfg = recipe["priors"]["planes"]

    def width(view, y):
        return np.ptp(row_spans(view, y)) / 2

    w, d = width(front, 0.0), width(side, 0.0)
    roof_w, roof_d = width(front, 0.48), width(side, 0.48)
    spans = row_spans(front, -0.2)
    gap = (spans[2] - spans[1]) * 0.5

    def openings(view):
        y, x = np.indices(view.z.shape)
        band = view.valid & (
            abs((view.camera.offset[1] - y) / view.camera.scale - cfg["row"]) < 0.115
        )
        wall = np.median(view.z[band])
        # Region selection comes from the predicted step, not the colour value.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (band & (view.z < wall - cfg["minStep"])).astype("uint8")
        )
        for label in range(1, count):
            x0, y0, dx, dy, area = stats[label]
            if min(dx, dy) < 0.08 * view.camera.scale or area < 0.5 * dx * dy:
                continue
            yield (
                (x0 + 0.5 * (dx - 1) - view.camera.offset[0]) / view.camera.scale,
                (view.camera.offset[1] - y0 - 0.5 * (dy - 1)) / view.camera.scale,
                dx / (2 * view.camera.scale),
                dy / (2 * view.camera.scale),
                wall - np.median(view.z[labels == label]),
            )

    def apply(axes, field):
        x, y, z = axes
        # Flat extrusion and a through cut, plus separate overhang.
        wall = np.minimum(np.minimum(w - abs(x), d - abs(z)), 0.5 - abs(y))
        wall = np.minimum(wall, np.maximum(abs(x) - gap, y - cfg["lintel"]))
        roof = np.minimum(
            np.minimum(roof_w - abs(x), roof_d - abs(z)), 0.025 - abs(y - 0.475)
        )
        result = np.maximum(wall, roof)
        tags = np.ones_like(field, dtype=np.uint8)
        for view, sign in ((front, 1), (rear, -1)):
            for cx, cy, dx, dy, depth in openings(view):
                window = np.minimum(
                    np.minimum(dx - abs(sign * x - cx), dy - abs(y - cy)),
                    sign * z - d + depth,
                )
                tags[-window < result] = 2
                result = np.minimum(result, -window)
        return result, tags

    return apply


def wings(views, recipe, *, name="wings"):
    """Assume swept membranes in an annotated part of the frontal projection."""
    front = views[0]
    cfg = recipe["priors"][name]

    def apply(axes, field):
        x, y, z = axes
        u, v = np.broadcast_arrays(
            front.camera.offset[0] + x[:, :, 0] * front.camera.scale,
            front.camera.offset[1] - y[:, :, 0] * front.camera.scale,
        )

        def sample(a):
            return cv2.remap(
                a.astype("f"),
                u.astype("f"),
                v.astype("f"),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=-2,
            )[:, :, None]

        boundary = sample(distances(front))

        # Smooth only valid depth samples. The main sweep and attachment are hypotheses.
        def blur(a):
            return ndimage.gaussian_filter(a.astype("f"), 4.0)

        observed = sample(
            blur(front.z * front.valid) / np.maximum(0.001, blur(front.valid))
        )
        plane = cfg["root"] - cfg["sweep"] * (abs(x) - 0.1)
        mid = plane + cfg["relief"] * (observed + 0.14)
        sheet = np.minimum(boundary, 0.5 * cfg["thickness"] - abs(z - mid))
        region = (abs(x) >= cfg["inner"]) & (y >= cfg["floor"])
        root = (abs(x) < 0.14) & (y < 0.09)
        surface = np.where(root, np.maximum(field, sheet), sheet)
        return np.where(region, surface, field), np.broadcast_to(
            region, field.shape
        ).astype("uint8")

    return apply


def thick(views, recipe):
    return wings(views, recipe, name="thick")


HOOKS = {"arms": arms, "planes": planes, "wings": wings, "thick": thick}
