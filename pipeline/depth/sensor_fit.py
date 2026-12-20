"""Calibrate a whole incoming frame against earlier visible surfaces.

Use both directions of the outline constraint. An earlier surface should
stay inside the incoming mask, and incoming pixels should have somewhere
to go behind every prior observation. All costs use original sensor pixels.
"""

import ctypes
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from base import ROOT, unit
from native_build import shared_object
from raster import interp
from .accumulate import projective, seek, lock
from .pose_support import _sample
from .registration import bilinear, distance
from .section import Sensor, raster_camera


class Clearance:
    """A continuous surrogate for the exact joint ray search. Positive is feasible."""

    def __init__(self, history, step):
        if not 1 <= len(history.locks) <= 16 or step < 1:
            raise ValueError("Need earlier cameras and a positive sampling interval")
        lib = shared_object(
            Path(__file__).with_name("accumulate.cpp"),
            ROOT / ".cache/libaccumulate.so",
            ["-std=c++17", "-O3", "-shared", "-fPIC"],
            stdlib=True,
        )
        self.search = ctypes.CDLL(str(lib)).ray_clearance
        self.search.argtypes = (
            [ctypes.c_int] * 2
            + [ctypes.c_void_p] * 6
            + [ctypes.c_double, ctypes.c_int, ctypes.c_void_p]
        )
        self.search.restype = ctypes.c_int
        cameras = [_sample(k.camera, step) for k in history.locks]
        self.matrices = np.ascontiguousarray([projective(k) for k in cameras], float)
        self.depth = []
        self.margin = []
        sizes = []
        for camera, obs in zip(cameras, history.locks, strict=True):
            z = obs.depth[::step, ::step]
            good = z > -9999.0
            if not good.any() or min(good.shape) < 2:
                raise ValueError("Empty previous surface")
            indices = ndi.distance_transform_edt(~good, return_distances=False, return_indices=True)
            self.depth.append(np.ascontiguousarray(z[tuple(indices)], "f"))
            d = distance(good)
            self.margin.append(np.ascontiguousarray((d - 0.5 * np.sign(d)) / camera.scale, "f"))
            sizes.append(good.shape[::-1])
        self.sizes = np.int32(sizes)
        self.ranges = np.array([k.ctypes.data for k in self.depth], np.uintp)
        self.levels = np.array([k.ctypes.data for k in self.margin], np.uintp)

    def query(self, cam, points, span, count=32):
        points = np.asarray(points)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not np.isfinite(points).all()
            or span <= 0
            or not np.isfinite(span)
            or count < 1
        ):
            raise ValueError("Expected finite camera samples and positive scale")
        xyz = np.ascontiguousarray(cam.unproject(points), float)
        line = np.ascontiguousarray(cam.unproject(points + np.array([0.0, 0.0, 1.0])) - xyz, float)
        out = np.empty(len(points), float)
        code = self.search(
            len(points),
            len(self.depth),
            *(
                a.ctypes.data
                for a in [self.matrices, self.sizes, self.ranges, self.levels, xyz, line]
            ),
            span * 0.85 / count,
            count,
            out.ctypes.data,
        )
        if code:
            raise ValueError("Unsupported camera set")
        return out


def _held(x, y, scale):
    """Spatial blocks reserved from this final calibration pass."""
    cell = max(1.0, 0.10 * scale)
    return (np.floor(x / cell).astype(int) + 3 * np.floor(y / cell).astype(int)) % 7 == 0


class _Fit:
    def __init__(self, first, mesh, views, start, domain, n, z, span, step):
        self.first = first
        self.mesh = mesh
        self.world = first.unproject(mesh[0])
        self.start = start
        self.origin = np.array(domain.shape[::-1]) * 0.5
        self.axis = start.unproject(np.r_[self.origin, start.offset[2]])
        self.span = span
        self.pixels = start.scale * span
        self.step = step
        self.initial = np.zeros(11)
        self.initial[7] = getattr(start, "inverse_distance", 0.0) * span
        self.initial[8:10] = (getattr(start, "center", self.origin) - self.origin) / self.pixels
        self.initial[10] = np.log(getattr(start, "aspect", 1.0))
        self.domain = domain
        self.n = n
        self.z = z
        self.history = lock(first, mesh, views)
        self.clearance = Clearance(self.history, max(1, (step + 1) // 2))
        coarse = domain[::step, ::step]
        self.s = scale = self.pixels / step
        self.outline = distance(coarse)
        self.depth = z[::step, ::step].copy()
        outside_idx = ndi.distance_transform_edt(
            ~coarse, return_distances=False, return_indices=True
        )
        self.depth = self.depth[tuple(outside_idx)]
        self.normal = unit(cv2.GaussianBlur(n[::step, ::step], (0, 0), 0.88))[tuple(outside_idx)]
        down = _sample(start, step)
        hit, bc, d = raster_camera(down, down.project(self.world), mesh[1], *coarse.shape[::-1])
        good = hit >= 0
        y, x = np.nonzero(good)
        points = down.unproject(np.c_[x, y, d[y, x]])
        normal = self.directions(hit, bc, good)
        fit = ~_held(x, y, scale)
        valid = fit & (self.outline[good] > 0.025 * scale) & (normal @ start.R[2] > 0.04)
        self.anchor = points[valid][::3]
        self.hull = distance(good)
        bridge = fit & (self.outline[good] > 0.025 * scale) & (self.hull[good] <= 0.16 * scale)
        self.ridge = points[bridge]
        self.fixed = np.c_[x[bridge], y[bridge]]
        self.direction = normal[valid][::3]
        rim = fit & (self.outline[good] < 0.20 * scale)
        self.shell = points[rim]
        self.remote = d[good][rim] < np.percentile(self.depth[coarse], 0.2) - span * 0.5
        reach = cv2.distanceTransform(np.uint8(~(coarse & ~good)), cv2.DIST_L2, 5)
        self.contact = np.exp(-np.square(reach[good][rim] / (0.124 * scale)))
        y, x = np.nonzero(coarse & (self.outline < 0.15 * scale))
        self.rays = np.c_[x * step, y * step, self.depth[y, x]][~_held(x, y, scale)]

    def directions(self, hit, bc, valid):
        rgb = interp(self.mesh[2], self.mesh[1], hit[valid], bc[valid])
        return unit((rgb - 127.5) / np.float32([-127.5, 127.5, 127.5])) @ self.first.R

    def camera(self, x):
        start = self.start
        rot = Rotation.from_rotvec(x[:3]).as_matrix() @ start.R
        scale = start.scale * np.exp(x[3])
        aspect = np.exp(x[10])
        offset = (
            np.r_[self.origin, start.offset[2]]
            + x[4:7] * [self.pixels, self.pixels, self.span]
            - (rot @ self.axis) * [scale, -scale * aspect, 1.0]
        )
        return Sensor(
            rot, scale, offset, self.origin + x[8:10] * self.pixels, x[7] / self.span, aspect
        )

    def optimise(self):
        """One pose proposal. Anchor depth and direction use a common robust loss."""
        contact, coverage, ridge = 1.0, 5.0, 4.0
        count = len(self.anchor)

        def residual(x):
            cam = self.camera(x)
            uv = cam.project(self.shell)[:, :2] / self.step
            outside = bilinear(self.outline, uv) / self.s
            hinge = np.minimum(0.0, outside - 0.004 - 0.012 * self.contact)
            weight = np.where(self.remote, 0.33, 1.0 + contact * self.contact)
            q = cam.project(self.anchor)
            xy = q[:, :2] / self.step
            direction = self.direction @ cam.R.T - unit(bilinear(self.normal, xy))
            gap = (q[:, 2] - bilinear(self.depth, xy)) / self.span
            margin = self.clearance.query(cam, self.rays, self.span) / self.span
            old = 2.0 * self.fixed - cam.project(self.ridge)[:, :2] / self.step
            loss = np.minimum(0.0, bilinear(self.hull, old) - 0.5) / self.s
            local = np.sqrt(np.sum((direction / 0.26) ** 2, axis=1) + (gap / 0.14) ** 2 + 0.03**2)
            prior = np.array([0.06, 0.08, 0.08, 0.05, 0.09, 0.09, 0.08, 0.06, 1.25, 1.25, 0.04])
            return np.concatenate(
                [
                    weight * hinge / 0.041 * np.sqrt(count / len(self.shell)),
                    coverage
                    * np.minimum(0.0, margin - 0.005)
                    / 0.023
                    * np.sqrt(count / len(self.rays)),
                    ridge * loss / 0.027 * np.sqrt(count / len(self.ridge)),
                    2.0 * local,
                    (x - self.initial) / prior * np.sqrt(count) * 0.074,
                ]
            )

        box = np.array(
            [
                0.17,
                0.16,
                0.13,
                0.135,
                0.18,
                0.18,
                0.19,
                0.175,
                1.8,
                1.8,
                0.135,
            ]
        )
        lo = -box.copy()
        lo[7] = 0
        fit = least_squares(
            residual,
            self.initial,
            bounds=(lo, box),
            loss="soft_l1",
            x_scale="jac",
            max_nfev=36,
            ftol=0.00005,
        )
        x = fit.x
        return x

    def proxy(self):
        """A subsampled surface for searching camera parameters only.

        Include the third corner when one vertex is missing, never a sheet
        across a missing neighbour. Every proposal still faces the full mesh.
        """
        # Coverage surrogate used only to propose the next pose.
        step = self.step
        grid = self.domain[::step, ::step]
        down = _sample(self.start, step)
        hit, bc, d = raster_camera(down, down.project(self.world), self.mesh[1], *grid.shape[::-1])
        valid = hit >= 0
        yy, xx = np.nonzero(valid)
        pos = down.unproject(np.c_[xx, yy, d[valid]])
        idx = np.full(grid.shape, -1, np.int32)
        idx[valid] = np.arange(len(pos))
        norm = self.directions(hit, bc, valid)
        i, j, k, l = [v.ravel() for v in (idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:])]
        tri = np.r_[
            np.c_[i, j, k],
            np.c_[i, k, l],
            np.c_[j[i < 0], k[i < 0], l[i < 0]],
            np.c_[i[k < 0], j[k < 0], l[k < 0]],
        ]
        tri = np.ascontiguousarray(tri[(tri >= 0).all(axis=1)], np.uint32)
        yy, xx = np.indices(grid.shape)
        fit = ~_held(xx, yy, self.s)
        train = fit & valid & (self.outline > 0.025 * self.s)
        self.proxy_surface = (pos, norm, tri, grid, fit, train)
        return bool(len(tri) and train.any())

    def metric(self, x, excess, missing):
        pos, norm, tri, grid, fit, train = self.proxy_surface
        cam = self.camera(x)
        down = _sample(cam, self.step)
        hit, bc, d = raster_camera(down, down.project(pos), tri, *grid.shape[::-1])
        rendered = hit >= 0
        ok = rendered & train
        # Identical samples throughout the refinement, including lost hits.
        chord = np.linalg.norm(
            unit(interp(norm, tri, hit[ok], bc[ok])) @ cam.R.T - self.normal[ok], axis=1
        )
        gap = (d[ok] - self.depth[ok]) / self.span
        loss = np.hypot(chord / 0.26, gap / 0.14)
        error = (np.minimum(3.0, loss).sum() + 3.0 * np.sum(~rendered & train)) / train.sum()
        # Integrate the missing support distance near the incoming silhouette.
        clearance = self.clearance.query(cam, self.rays, self.span, count=24) / self.span
        bad = np.maximum(0.0, 0.004 - clearance)
        unreachable = (np.minimum(1.0, bad / 0.008).sum() + np.sum(bad) * 10.0) / train.sum()
        outer = rendered & ~grid & fit
        outline = np.maximum(0.0, -self.outline[outer] - 0.5) / self.s
        outside = (outer.sum() + np.minimum(1, outline / 0.10).sum()) / train.sum()
        jumps = np.maximum(0.0, chord - 0.42).sum() / train.sum()
        prior = np.array([0.06, 0.08, 0.08, 0.05, 0.09, 0.09, 0.08, 0.06, 1.25, 1.25, 0.05])
        stay = 0.00025 * np.sum(np.square((x - self.initial) / prior))
        return error + excess * outside + missing * unreachable + 2.0 * jumps + stay

    def polish(self, x, excess, missing, rounds=13):
        # Deterministic paired differences on common sensor samples.
        box = np.array([0.17, 0.16, 0.13, 0.135, 0.18, 0.18, 0.19, 0.175, 1.8, 1.8, 0.135])
        lo = -box.copy()
        lo[7] = 0
        base = np.array([0.008, 0.008, 0.006, 0.007, 0.012, 0.012, 0.005, 0.006, 0.09, 0.09, 0.007])

        def val(y):
            return self.metric(y, excess, missing)

        x = x.copy()
        value = val(x)

        def select(delta):
            nonlocal x, value
            before = x.copy()
            for r in [-1, 1]:
                y = np.clip(before + delta * r, lo, box)
                cost = val(y)
                if cost < value:
                    value, x = cost, y

        # Rotations, optical centre and scale can be strongly coupled.
        step = 1.0
        for n in range(rounds):
            prev = x.copy()
            indices = np.arange(len(x))
            if n % 2:
                indices = indices[::-1]
            for i in indices:
                move = np.zeros_like(x)
                move[i] = base[i] * step
                select(move)
            if np.array_equal(prev, x):
                step *= 0.6
            else:
                select(x - prev)
                if n % 3 == 2:
                    step *= 0.77
            if step < 0.14:
                break
        return x

    def score(self, cam):
        # Denser raster, fixed independent blocks. A previous surface may
        # disappear at the edge under a proposed lens. Charge those pixels
        # the same capped penalty as complete directional disagreement.
        step = max(1, self.step // 3)
        mask = self.domain[::step, ::step]
        lens = _sample(cam, step)
        hit, bc, d = raster_camera(lens, lens.project(self.world), self.mesh[1], *mask.shape[::-1])
        valid = mask & (hit >= 0)
        if not hasattr(self, "held"):
            y, x = np.nonzero(mask)
            hold = np.zeros_like(mask)
            hold[y, x] = _held(x, y, self.pixels / step)
            self.held = hold & valid & (distance(mask) > 0.025 * self.pixels / step)
        selected = valid & self.held
        target = self.n[::step, ::step][selected]
        mapped = self.directions(hit, bc, selected) @ cam.R.T
        chord = np.linalg.norm(mapped - unit(target), axis=1)
        difference = abs(d[selected] - self.z[::step, ::step][selected])
        residual = np.hypot(chord / 0.26, difference / (self.span * 0.14))
        loss = (np.sum(np.minimum(3.0, residual)) + 3.0 * np.sum(self.held & ~valid)) / max(
            1, np.sum(self.held)
        )
        yy, xx = np.nonzero(mask & ~valid)
        shifts = seek(
            cam,
            np.c_[xx, yy] * step,
            self.z[::step, ::step][yy, xx],
            self.history,
            -0.9 * self.span,
            0.9 * self.span,
            shrink=0,
            margin=0.25,
            stride=0.001 * self.span,
            iterations=0,
        )
        return dict(
            step=step,
            domain=int(np.sum(mask)),
            held=int(np.sum(self.held)),
            heldError=float(loss),
            heldUnavailable=int(np.sum(self.held & ~valid)),
            heldAngle95=float(
                np.percentile(np.degrees(2 * np.arcsin(np.minimum(1.0, 0.5 * chord))), 95)
            )
            if len(chord)
            else 180.0,
            heldDepth95=float(np.percentile(difference, 95)) if len(difference) else self.span,
            unreachable=int(np.sum(~np.isfinite(shifts))),
            outside=int(np.sum(~mask & (hit >= 0))),
        )


def improves(before, after):
    return (
        after["heldError"] < before["heldError"]
        and after["unreachable"] <= before["unreachable"]
        and after["outside"] <= before["outside"]
    )


def calibrate(first, mesh, views, start, domain, n, z, span):
    """Select a global projection. The original sensor always remains an option."""
    if not domain.any() or not np.isfinite(z[domain]).all() or not np.isfinite(span) or span <= 0:
        raise ValueError("Missing depth or invalid scene scale")
    step = max(1, round(max(domain.shape) / 290))
    fit = _Fit(first, mesh, views, start, domain, n, z, span, step)
    if min(len(fit.anchor), len(fit.rays), len(fit.shell), len(fit.ridge)) < 16 or not fit.proxy():
        return start, dict(reason="Insufficient visible overlap or outline")
    baseline = fit.score(start)
    if not baseline["held"]:
        return start, dict(reason="No independent anchor samples")
    proposal = fit.optimise()
    trials = []
    winner = start
    chosen = None

    def merit(row):
        return (row["outside"] + 3 * row["unreachable"]) / row["domain"] + row["heldError"]

    # A missing pixel can leave a hole through the entire model. An
    # excess silhouette can also be a crop in the original capture. Sweep
    # their relative cost, then test each candidate with the same vetoes.
    for excess, missing in [(0.25, 2.0), (0.50, 2.0), (0.50, 4.0), (0.50, 6.0)]:
        lens = fit.camera(fit.polish(proposal, excess, missing))
        row = fit.score(lens)
        row.update(
            excessWeight=excess,
            missingWeight=missing,
            camera=lens.record(),
            eligible=improves(baseline, row),
        )
        if row["eligible"] and (chosen is None or merit(row) < merit(trials[chosen])):
            chosen = len(trials)
            winner = lens
        trials.append(row)
    return winner, dict(
        original=start.record(),
        baseline=baseline,
        proposal=fit.camera(proposal).record(),
        selected=chosen,
        trials=trials,
    )
