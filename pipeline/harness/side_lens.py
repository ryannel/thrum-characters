"""Neutral profile pose search, independent of any expression or lip target.

Refine the outline above the mouth and evaluate the cameras against
independent image fields in the orbit, upper face and external ear.
Lengths in this module are in millimetres. Angles are in degrees.
"""

from harness.stage import Lens
from scipy.spatial.transform import Rotation
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from inspection.visibility import dice
from raster import raster
import cv2
import numpy as np
from harness.profile_anchor import register
from inspection.projection import draw


def shifted(base, anchor, x):
    x = np.asarray(x, float)
    if (
        x.shape != (6,)
        or not np.isfinite(x).all()
        or np.shape(anchor) != (3,)
        or not np.isfinite(anchor).all()
    ):
        raise ValueError("Check pose update")
    # Incremental camera in local pivot coordinates, screen translation in mm.
    z = (anchor - base.origin) @ base.R.T
    if z[2] * base.inverse >= 0.999 or abs(x[5]) > 30:
        raise ValueError("Invalid pivot or focal change")
    R = Rotation.from_euler("yxz", x[[2, 3, 4]], degrees=True).as_matrix() @ base.R
    org = anchor - z @ R
    f = base.focal * np.exp(0.01 * x[5])
    center = base.center + (
        x[:2] * base.focal
        - (f - base.focal) * z[:2] * [1, -1] / (1 - z[2] * base.inverse)
    )
    return Lens(base.size, R, org, f, center, base.inverse)


def yaw(c):
    return float(np.degrees(np.arctan2(c.R[2, 0], c.R[2, 2])))


class UpperFace:
    def __init__(
        self, lens, tag, pts, tri, foreground, marks, pivot, pitch, lip_height
    ):
        if (
            len(pts) < 4
            or pts.shape[1:] != (3,)
            or not np.isfinite(pts).all()
            or not 0 < pitch < 2.0
            or not np.isfinite(lip_height)
            or foreground.ndim != 2
            or foreground.dtype != bool
            or not foreground.any()
            or foreground.all()
            or tag.shape[1:] != (3,)
            or not np.isfinite(tag).all()
            or len(tag) == 0
            or marks.shape[1:] != (2,)
            or np.shape(pivot) != (3,)
            or not np.isfinite(pivot).all()
            or np.any(tag[:, :2] != np.floor(tag[:, :2]))
            or tag[:, :2].min() < 0
            or np.any(tag[:, 2] <= 0)
            or tag[:, 0].max() >= len(pts)
            or tag[:, 1].max() >= len(marks)
            or tri.shape[1:] != (3,)
            or not len(tri)
            or tri.dtype.kind not in "iu"
            or tri.min() < 0
            or tri.max() >= len(pts)
        ):
            raise ValueError("Check neutral calibration data")
        self.base = lens
        self.pivot = pivot
        self.pitch = pitch
        self.pts = pts
        self.tri = tri
        self.fg = fg = foreground
        self.w = fg.shape[1]
        self.h = fg.shape[0]
        self.scale = np.array([self.w, self.h]) / lens.size
        ix, k, sigma = tag.T
        idx = ix.astype(int)
        keep = (sigma < 3) & ~np.isin(k, [61, 291, 0, 17])
        keep &= (np.sign(pts[idx, 0]) * lens.R[2, 0] > -0.24) | (abs(pts[idx, 0]) < 6.0)
        self.points = pts[idx[keep]]
        self.markers = marks[k[keep].astype(int)]
        if len(self.markers) < 5 or not np.isfinite(self.markers).all():
            raise ValueError("Missing upper face observations")

        def dt(mask):
            return cv2.distanceTransform(
                mask.astype("B"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )

        f = (dt(fg) - dt(~fg)) * pitch / self.scale[0]
        self.field = cv2.GaussianBlur(f, (0, 0), 1.2)
        self.y0 = lip_height
        self.reg = np.array([5.0, 5.0, 18.0, 4.0, 3.0, 5.0])

    def edge(self, c):
        proj = c.project(self.pts)
        proj[:, :2] = (proj[:, :2] + 0.5) * self.scale - 0.5
        hit, b, z = raster(proj, self.tri, self.w, self.h)
        m = hit >= 0
        ii, jj = np.nonzero(m & (cv2.erode(m.astype("B"), np.ones((3, 3), "B")) == 0))
        weights = b[ii, jj]
        p = np.einsum(
            "ni,nij->nj",
            np.c_[1.0 - weights.sum(1), weights],
            self.pts[self.tri[hit[ii, jj]]],
        )
        upper = p[:, 1] > self.y0 + 20.0
        return p[upper], m

    def sil(self, c, p):
        xy = (c.project(p)[:, :2] + 0.5) * self.scale - 0.5
        return (
            map_coordinates(self.field, xy[:, ::-1].T, order=1, mode="nearest")
            - 0.5 * self.pitch / self.scale[0]
        )

    def data(self, c):
        return (c.project(self.points)[:, :2] - self.markers) * self.pitch

    def calc(self, x):
        return shifted(self.base, self.pivot, x)

    def fit(self, start, n=5, fix_yaw=True, weight=1.0):
        if n < 1 or not 0 < weight < np.inf:
            raise ValueError("Check calibration settings")
        x = np.array(start, float)
        limit = np.array([20.0, 20.0, 32.0, 12.0, 10.0, 15.0])
        if x.shape != (6,) or not np.isfinite(x).all() or np.any(abs(x) > limit):
            raise ValueError("Check pose search bounds")
        if fix_yaw:
            limit = np.delete(limit, 2)
        for t in range(n):
            p, m = self.edge(self.calc(x))
            if len(p) < 60:
                raise ValueError("Check outline")

            def cost(u):
                y = u
                c = self.calc(y)
                return np.r_[
                    y / self.reg,
                    self.data(c).ravel() / 2.0,
                    self.sil(c, p) * np.sqrt(32.0 / len(p)) * weight / 2.0,
                ]

            def uparam(h):
                return np.insert(h, 2, start[2]) if fix_yaw else h

            x = uparam(
                least_squares(
                    lambda h: cost(uparam(h)),
                    np.delete(x, 2) if fix_yaw else x,
                    bounds=(-limit, limit),
                    loss="soft_l1",
                    f_scale=1.5,
                    diff_step=0.0001,
                    max_nfev=32,
                ).x
            )
        return x

    def stats(self, x):
        c = self.calc(x)
        p, m = self.edge(c)
        d = self.data(c)
        line = self.sil(c, p)
        return dict(
            yaw=yaw(c),
            landmark_rms=float(np.sqrt(np.mean(d**2))),
            outline_rms=float(np.sqrt(np.mean(line**2))),
            silhouette_dice=dice(m, self.fg),
        )

    def candidates(self, *, increments=range(-6, 31, 3)):
        if abs(yaw(self.base)) < 54.0 or abs(yaw(self.base)) > 110.0:
            raise ValueError("Need a side view")
        yield np.zeros(6)
        for offset in increments:
            x = np.zeros(6)
            x[2] = float(offset) * np.sign(self.base.R[2, 0])
            if not 50.0 <= abs(yaw(self.calc(x))) <= 110.0:
                continue
            yield self.fit(x)

    def evaluate(self, x, plane, reading, eye, ear):
        c = self.calc(x)
        screen = draw(c, plane, self.pts, self.tri, np.ones(len(self.tri), int))
        xyz = screen.sample(self.pts, self.tri)
        active = reading.valid & (screen.hit >= 0) & (screen.normal[:, :, 2] > 0.14)
        top = (xyz[:, :, 1] > self.y0 + 20.0) & (xyz[:, :, 1] < self.y0 + 104.0)
        upper = top & (xyz[:, :, 2] > self.pivot[2] - 8.0)
        near = top & (np.linalg.norm(xyz - eye, axis=2) < 19.0)
        output = self.stats(x)
        for name, zone in [("upper", upper), ("orbit", near)]:
            use = zone & active
            if np.count_nonzero(use) < 40:
                raise ValueError("No visible support at " + name)
            theta = np.arccos(
                np.clip(
                    np.einsum("ni,ni->n", screen.normal[use], reading.normal[use]),
                    -1.0,
                    1.0,
                )
            )
            # The point map has a free depth offset. Keep its residual
            # independent of the normal measurement used to rank candidates.
            dz = screen.depth[use] - reading.z[use]
            output[name] = dict(
                angle=float(np.median(np.degrees(theta))),
                depth_mad=float(np.median(abs(dz - np.median(dz)))),
                area=float(use.sum() * plane.step**2),
            )
        point = plane.uv(c.project(ear)[:2])
        offset, scale, corr = register(
            screen.normal, reading.normal, point, 0.001 * plane.step
        )
        output["ear"] = dict(
            shift=(offset * plane.step).tolist(), scale=scale, corr=corr
        )
        output["parameters"] = x.tolist()
        return output


def objective(row):
    """Fixed development criterion. Keep every component in the receipt."""
    e = row["ear"]
    shift = np.linalg.norm(e["shift"]) if e["corr"] >= 0.28 else 32.0
    return float(
        row["upper"]["angle"] / 10.0
        + row["orbit"]["angle"] / 15.0
        + row["outline_rms"] / 5.0
        + min(50.0, shift) / 30.0
        + row["landmark_rms"] / 12.0
    )
