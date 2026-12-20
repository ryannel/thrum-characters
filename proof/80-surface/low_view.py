"""Head-specific authority for the under-jaw view, separate from the depth solver.

Looking up at a chin often changes the expression. A lower exposure may
observe new skin without being allowed to contribute closed lids. The fixed
comparison domain is NEVER cut. Training support and evaluation are separate.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

# Ring around each opening, in the landmark convention used for calibration.
RINGS = np.array([
    [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
])


@dataclass(frozen=True)
class Guard:
    xyz: np.ndarray
    low: np.ndarray | None

    def protected(self, camera, shape):
        """Union of projected and detected openings plus a lid-width margin."""
        out = np.zeros(shape, np.uint8)
        width = np.linalg.norm(self.xyz[:, 8] - self.xyz[:, 0], axis=1)
        if not (np.isfinite(width).all() and (width > 0).all()):
            raise ValueError("Invalid front eye tracks")
        for i, projected in enumerate(camera.project(self.xyz)[..., :2]):
            points = projected
            if self.low is not None:
                low = self.low[i]
                # Only trust a proposed track near the independent projection.
                if (np.isfinite(low).all() and
                        np.linalg.norm(low.mean(0) - projected.mean(0)) < width[i] * camera.scale):
                    points = np.vstack((points, low))
            poly = cv2.convexHull(np.rint(points).astype(np.int32))
            cv2.fillConvexPoly(out, poly, 1)
        # Centring error and the lid fold occupy a fraction of the eye length.
        radius = max(1, round(0.25 * camera.scale * np.mean(width)))
        return cv2.distanceTransform(1 - out, cv2.DIST_L2, 5) <= radius


def eye_guard(s, first, depth):
    """Derive prior 3D anchors from the *fixed* front exposure, never the fit below."""
    from clay.registration import inputs

    panels = inputs(s.path)[0]
    uv = (panels["front"].points[RINGS] + 0.5) * 4 - 0.5
    x, y = np.rint(uv).astype(np.int32).reshape(-1, 2).T
    if not ((0 <= x) & (x < depth.shape[1]) & (0 <= y) & (y < depth.shape[0])).all():
        raise ValueError("Eye track outside front grid")
    z = depth[y, x]
    if not np.isfinite(z).all() or (z < -100 * s.fixture.span).any():
        raise ValueError("Missing range in front eye tracks")
    world = first.unproject(np.column_stack((uv.reshape(-1, 2), z))).reshape(2, -1, 3)
    low = getattr(panels.get("below"), "points", None)
    if low is not None and len(low) > RINGS.max():
        low = (low[RINGS] + 0.5) * 4 - 0.5
    else:
        low = None
    return Guard(world, low)


def calibration_data(mask, z, normals, protected):
    """Neutral continuation for the camera fit only. No holes in the silhouette.

    Extend the nearest unprotected samples over the interior before low-pass
    filtering. Never supply these estimates for scoring or surface creation.
    """
    trusted = mask & ~protected
    if not trusted.any():
        raise ValueError("No unaffected camera support")
    y, x = np.where(mask & protected)
    if not len(y):
        return z, normals
    radius = max(1, int(np.ceil(np.sqrt(len(y) / (2 * np.pi)))))
    bounds = np.s_[max(0, y.min()-radius):y.max()+radius+1,
                   max(0, x.min()-radius):x.max()+radius+1]
    roi = trusted[bounds]
    if not roi.any():
        raise ValueError("Missing local calibration support")
    iy, ix = ndi.distance_transform_edt(~roi, return_distances=False, return_indices=True)
    region = (mask & protected)[bounds]

    def continued(a):
        b = a.copy()
        local = a[bounds][iy, ix]
        # Filter within the small crop in a computation proportional to its area.
        smoothed = cv2.blur(local, (radius | 1, radius | 1))
        b[bounds][region] = smoothed[region]
        return b

    return continued(z), continued(normals)


def check_first_hits(first, incoming, prior, merged, mask, shield):
    """Re-open exported geometry and ensure no new face wins a protected ray."""
    from depth.section import raster_camera

    w, h = mask.shape[::-1]
    def render(mesh):
        q, t, _ = mesh
        hit, _, d = raster_camera(incoming, incoming.project(first.unproject(q)), t, w, h)
        return hit[shield], d[shield]

    ids, depth = render(prior)
    now, actual = render(merged)
    if not np.array_equal(ids, now) or not np.array_equal(depth, actual):
        raise ValueError("The under-jaw exposure changed a protected eyelid ray")
    return dict(protected=int((shield & mask).sum()), inherited=int(((ids >= 0) & mask[shield]).sum()),
                silhouettePixels=int(mask.sum()), newFirstHits=0)

