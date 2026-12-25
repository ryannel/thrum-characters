"""Visible lip and cheek boundaries on a shared 3-D material chart.

The visible opening can be formed by a wet boundary, a rolled outer lip
or an intervening cheek. The moving constraint has to follow the triangle
actually responsible for the cut in this camera. Teeth and tongue can hide
these triangles, but never receive a soft-tissue update.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from harness.lid_motion import Planes
from harness.oral_pressure import weights
from harness.silhouette_motion import studio_edge
from inspection.visibility import dice
from raster import raster


def largest(mask, step):
    r = max(1, round(0.5 / step))
    q = cv2.morphologyEx(
        mask.astype("B"), cv2.MORPH_CLOSE, np.ones((r * 2 + 1, r * 2 + 1), "B")
    )
    n, u, stats, _ = cv2.connectedComponentsWithStats(q)
    if n < 2 or np.all(q):
        raise ValueError("Missing or truncated mouth")
    return u == (1 + np.argmax(stats[1:, 4]))


@dataclass(frozen=True)
class Border:
    xy: np.ndarray
    axis: np.ndarray
    inside: np.ndarray
    outside: np.ndarray

    @classmethod
    def sample(cls, mask, step):
        """Half-pixel positions, outward normals and both material addresses."""
        if mask.ndim != 2 or mask.dtype != bool or not 0.0 < step < 2.0:
            raise ValueError("Check screen region")
        a = np.arange(mask.size).reshape(mask.shape)
        start = []
        end = []
        for i, j in [(a[1:], a[:-1]), (a[:, 1:], a[:, :-1])]:
            keep = mask.ravel()[i] != mask.ravel()[j]
            x, y = i[keep], j[keep]
            first = mask.ravel()[x]
            start.append(np.where(first, x, y))
            end.append(np.where(first, y, x))
        i = np.concatenate(start)
        j = np.concatenate(end)

        def xy(row):
            return np.stack(np.unravel_index(row, mask.shape)[::-1], axis=1)

        p = 0.5 * (xy(i) + xy(j))
        blur = cv2.GaussianBlur(mask.astype("f"), (0, 0), 0.55 / step)
        dy, dx = np.gradient(blur)
        n = -np.c_[dx.ravel()[i], dy.ravel()[i]] - np.c_[dx.ravel()[j], dy.ravel()[j]]
        n /= np.maximum(1.0e-7, np.linalg.norm(n, axis=1, keepdims=True))
        return cls(p * step, n, i, j)

    def at(self, index):
        return Border(
            self.xy[index], self.axis[index], self.inside[index], self.outside[index]
        )

    def pairs(self, target, max_distance=11.0, tilt=2.1):
        """Symmetric, orientation-aware closest contours.

        Do not join the top of a very narrow aperture to its bottom.
        """
        if not len(self.xy) or not len(target.xy):
            return
        a = np.c_[self.xy, tilt * self.axis]
        b = np.c_[target.xy, tilt * target.axis]
        for reverse in [False, True]:
            if reverse:
                i = cKDTree(a).query(b)[1]
                j = np.arange(len(b))
            else:
                j = cKDTree(b).query(a)[1]
                i = np.arange(len(a))
            delta = target.xy[j] - self.xy[i]
            norm = target.axis[j] if not reverse else self.axis[i]
            cos = np.einsum("ni,ni->n", self.axis[i], target.axis[j])
            gap = np.linalg.norm(delta, axis=1)
            use = (cos > 0.28) & (gap < max_distance)
            if not np.any(use):
                continue
            u = i[use]
            residual = np.einsum("ni,ni->n", delta[use], norm[use])
            robust = np.minimum(1.0, 2.3 / np.maximum(gap[use], 0.01))
            # Repeated target points should not drag a single corner.
            count = np.bincount(u, minlength=len(a))[u]
            w = np.sqrt(robust / count) * cos[use]
            yield u, norm[use], residual, w


class MouthCamera:
    def __init__(self, s, g):
        if s.split != "fit":
            raise ValueError("No fit on reserved images")
        self.shot = s
        step = s.plane.step
        self.regions = {}
        self.borders = {}
        self.quality = {}
        use = np.ones(s.plane.size[::-1], bool)
        if s.profile:
            w, h = s.plane.size
            edge = studio_edge(s.rgb[:, :: s.profile], (0, 0, w, h))
            rows = np.isfinite(edge)
            # Ignore unresolved scan lines, without creating an edge there.
            if rows.sum() < h // 2:
                raise ValueError("Unstable profile")
            x = np.interp(np.arange(h), np.flatnonzero(rows), edge[rows])
            skin = (np.arange(w)[None, :] <= x[:, None])[:, :: s.profile].copy()
            b = Border.sample(skin, step)
            self.borders["profile"] = b.at(rows[b.inside // w] & rows[b.outside // w])
            self.regions["profile"] = skin
            self.quality["profile"] = 1.0
            use = cv2.erode(skin.astype("B"), np.ones((7, 7), "B")).astype(bool)
        for k in ("opening", "whole"):
            r = g[k]
            if r.likely.shape != use.shape:
                raise ValueError("Inconsistent source crop")
            if r.split_dice < 0.58 or r.likely.sum() * step**2 < 2.0:
                continue
            m = largest(r.likely, step)
            b = Border.sample(m, step)
            keep = use.ravel()[b.outside] & use.ravel()[b.inside]
            self.regions[k] = m
            self.borders[k] = b.at(keep)
            self.quality[k] = float(r.split_dice)


@dataclass
class Visible:
    hit: np.ndarray
    bc: np.ndarray
    z: np.ndarray
    skin: np.ndarray
    regions: dict

    def trace(self, kind, step):
        line = Border.sample(self.regions[kind], step)
        i, j = line.inside, line.outside
        z = self.z.ravel()
        skin = self.skin.ravel()
        if kind == "profile":
            index = i
            keep = skin[i]
        elif kind == "opening":
            # Never pull a temple or a far lip from behind a foreground tooth.
            index = j
            keep = skin[j] & (z[j] >= z[i] - 0.7)
        elif kind == "whole":
            index = np.where(z[i] >= z[j], i, j)
            keep = skin[i] & skin[j]
        else:
            raise ValueError(kind)
        return line.at(keep), index[keep]


class Surface:
    def __init__(self, tri, part, chart, L, mobile):
        self.tri = tri
        self.part = part
        self.chart = chart
        self.n = len(chart)
        if (
            not sparse.issparse(L)
            or L.shape != (self.n, len(mobile))
            or mobile.ndim != 1
            or mobile.dtype != bool
            or tri.shape != (len(part), 3)
            or tri[part == 1].max() >= len(chart)
            or np.min(part) < 1
            or not np.isfinite(chart).all()
        ):
            raise ValueError("Check material coordinates")
        self.limit = L
        self.op = L[:, mobile]
        self.system = Planes(self.op.shape[1])

    def project(self, camera, geometry):
        s = camera.shot
        clip = s.plane.clip(s.camera.project(geometry))
        h, b, z = raster(clip, self.tri, *s.plane.size)
        skin = (h >= 0) & (self.part[h] == 1)
        inside = (h >= 0) & (self.part[h] >= 5)
        r = np.full(h.shape, 12.0)
        e = b[skin]
        r[skin] = np.einsum(
            "ij,ij->i", self.chart[self.tri[h[skin]]], np.c_[1 - e.sum(1), e]
        )
        regions = {
            "opening": inside | (r < 2.0),
            "whole": inside | (r < 7.5),
            "profile": h >= 0,
        }
        return Visible(h, b, z, skin, regions)

    def rows(
        self, camera, v, current, *, wet=1.0, dry=1.0, profile=1.0, step_limit=3.0
    ):
        """Return rows on material offsets *from the starting sculpt*."""
        if current.shape != (self.op.shape[1], 3) or not np.isfinite(current).all():
            raise ValueError("Check mobile coordinates")
        s = camera.shot
        step = s.plane.step
        image = self.project(camera, v)
        step_vec = current.ravel()
        rows = []
        stats = {}
        for k, target in camera.borders.items():
            strength = {"opening": wet, "whole": dry, "profile": profile}[k]
            border, pix = image.trace(k, step)
            stats[k] = dict(dice=dice(camera.regions[k], image.regions[k]), samples=0)
            errors = []
            for j, normal, diff, w in border.pairs(target):
                addrs = pix[j]
                t = self.tri[image.hit.ravel()[addrs]]
                uv = image.bc.reshape(-1, 2)[addrs]
                if np.any(t >= self.n):
                    raise ValueError("Non-skin surface in solve")
                bary = np.c_[1.0 - uv.sum(1), uv]
                points = np.einsum("ij,ijk->ik", bary, v[t])
                J = s.camera.differential(points) * s.plane.pitch
                vec = np.einsum("ni,nij->nj", normal, J)
                B = weights(t, bary, self.n) @ self.op
                use = np.asarray(B.sum(axis=1)).ravel() > 0.63
                if not use.any():
                    continue
                matrix = self.system.matrix(B[use], vec[use])
                gap = diff[use]
                goal = matrix @ step_vec + np.clip(gap, -step_limit, step_limit)
                factor = w[use] * camera.quality[k] * strength * np.sqrt(step * 0.5)
                errors.append(np.abs(gap))
                if strength:
                    rows.append(
                        (matrix.multiply(factor[:, None]).tocsr(), goal * factor)
                    )
            if errors:
                e = np.concatenate(errors)
                stats[k].update(
                    samples=int(len(e)),
                    median=float(np.median(e)),
                    q90=float(np.quantile(e, 0.90)),
                )
        return rows, stats
