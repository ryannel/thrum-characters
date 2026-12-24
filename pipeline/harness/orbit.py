"""Shared-shape bundle fit for open-stance technical turns.

Camera axes in Y-up metres, pixels measured at centres. Requested yaw and
elevation are initial estimates. The fit may only use the training views.
"""

import numpy as np
from scipy.spatial import cKDTree
from harness.fit import edges
from harness.open_pose import OpenPose, OPEN
from harness.pose import axis, SIDES
from harness.space import BodySpace, pair, delta, rig_data
from raster import raster


def extended(description):
    space = BodySpace(description)
    extra = {
        "Pelvis depth": (0.24, "hip/hip-scale-depth"),
        "Gluteal volume": (0.29, "buttocks/buttocks-volume"),
        "Thigh depth": (0.21, "legs/{}-upperleg-scale-depth"),
        "Lower leg depth": (0.20, "legs/{}-lowerleg-scale-depth"),
        "Ankle girth": (0.24, "feet/measure-ankle-circ"),
        "Foot width": (0.16, "feet/{}-foot-scale-horiz"),
        "Deltoid": (0.23, "arms/{}-upperarm-shoulder-muscle"),
        "Torso taper": (0.29, "torso/torso-vshape"),
        "Abdominal tone": (0.27, "stomach/stomach-tone"),
        "Neck depth": (0.2, "neck/neck-scale-depth"),
        "Rib span": (0.25, "torso/measure-frontchest-dist"),
        "Calf muscle": (0.22, "legs/{}-lowerleg-muscle"),
    }
    if description["frame"] == "female":
        extra["Chest spacing"] = (0.33, "breast/breast-dist")
        extra["Chest height"] = (
            0.31,
            ("breast/breast-trans-up", "breast/breast-trans-down"),
        )
        extra["Chest curve"] = (
            0.28,
            ("breast/breast-volume-vert-up", "breast/breast-volume-vert-down"),
        )
        prefix = "breast/female-young-averagemuscle-averageweight-averagecup-"
        extra["Chest support"] = (
            0.33,
            (prefix + "maxfirmness", prefix + "minfirmness"),
        )
    extra["Waist level"] = (0.24, ("hip/hip-waist-up", "hip/hip-waist-down"))
    new = np.stack(
        [
            pair(name)
            if isinstance(name, str)
            else 0.5 * (delta(name[0]) - delta(name[1]))
            for sig, name in extra.values()
        ]
    )
    space.modes = np.vstack([space.modes, new])
    space.names += list(extra)
    space.n = len(space.names)
    space.sigma = np.r_[space.sigma, [s for s, name in extra.values()]]
    space.full = space.modes.reshape(len(space.modes), -1)
    reg = rig_data()[2]
    space.regressed = np.vstack(
        [space.regressed, np.stack([(reg @ v)[: len(space.bones)] for v in new])]
    )
    return space


def rotate(params):
    return axis(params[:, 5], "z") @ axis(params[:, 4], "x") @ axis(-params[:, 3], "y")


def project(v, c, height):
    r = rotate(c)
    xyz = (v - [0, height / 2, 0]) @ r.transpose(0, 2, 1)
    k = c[:, None, 2] / (1 - xyz[:, :, 2] * c[:, None, 6])
    return xyz[:, :, :2] * k[:, :, None] + c[:, None, :2], xyz[:, :, 2]


def features(xy, n, radius=0.026):
    return np.column_stack([xy, n * radius])


class Camera:
    def __init__(self, name, field, height):
        self.name = name
        self.height = height
        self.mask = field["mask"]
        self.size = self.mask.shape[::-1]
        yaw, tilt = field["angle"]
        yy, xx = np.where(self.mask)
        self.centre = np.array(
            [0.5 * (xx.min() + xx.max()), 0.5 * (yy.min() + yy.max())]
        )
        self.pitch = height / np.ptp(yy)
        self.points = self.metric(field["pose"][:, :2])
        self.visible = field["pose"][:, 2]
        self.yaw = yaw
        self.init = np.array(
            [0.0, 0.0, 1.0 / np.cos(np.deg2rad(tilt)), yaw, tilt, 0.0, 0.10]
        )
        self.sigma = np.array([0.050, 0.032, 0.027, 6.0, 3.7, 1.0, 0.092])
        if abs(tilt) > 1:
            self.sigma[[0, 1, 2, 3, 4, 5, 6]] = [
                0.093,
                0.138,
                0.26,
                16.0,
                12.0,
                6.0,
                0.15,
            ]
        elif yaw % 180 == 0:
            self.sigma[3:5] = [1.65, 2.4]
        self.xy, self.normal = edges_xy(self.mask, self)
        self.tree = cKDTree(features(self.xy, self.normal))

    def metric(self, pixels):
        return (pixels - self.centre) * [self.pitch, -self.pitch]

    def pixels(self, xy):
        return xy / [self.pitch, -self.pitch] + self.centre

    def raw(self, v, params):
        xy, z = project(v[None], params[None], self.height)
        return np.column_stack([self.pixels(xy[0]), z[0]])

    def raster(self, v, f, params):
        return raster(self.raw(v, params), f, *self.size)

    def correspond(self, v, f, params, count=750):
        hit, bc, _ = self.raster(v, f, params)
        px, n = edges(hit >= 0)
        if len(px) < 20:
            raise ValueError(f"{self.name} projection out of range")
        xy = self.metric(px)
        a = np.arange(len(px))
        b = np.arange(len(self.xy))
        if count:
            a = a[np.linspace(0, len(a) - 1, count // 2, dtype=int)]
            b = b[np.linspace(0, len(b) - 1, count // 2, dtype=int)]
        j = self.tree.query(features(xy[a], n[a]))[1]
        i = cKDTree(features(xy, n)).query(features(self.xy[b], self.normal[b]))[1]
        p, q = np.r_[a, i], np.r_[j, b]
        w = np.clip((n[p] * self.normal[q]).sum(1), 0, 1) ** 2
        u, t = px[p].T
        bary = bc[t, u]
        tri = f[hit[t, u]]
        bary = np.column_stack([1 - bary.sum(1), bary])
        normal = self.normal[q]
        d = ((xy[p] - self.xy[q]) * normal).sum(1)
        return tri, bary, normal, d, w


def edges_xy(mask, camera):
    xy, n = edges(mask)
    return camera.metric(xy), n


def landmarks(st, cam, ob):
    points = []
    indices = []
    tolerances = []

    def add(name, j, sigma):
        if ob.visible[j] > 0.48:
            points.append(st.centres[name])
            indices.append(j)
            tolerances.append(sigma)

    profile = abs(np.sin(np.radians(ob.yaw)))
    back = np.cos(np.radians(ob.yaw)) < -0.05
    for i, side in enumerate(SIDES):
        away = profile > 0.25 and (i == 0) != (ob.yaw > 0)
        factor = 1 + profile * (1.9 if away else 0.5)
        for k, start, tol in [
            ("Arm", 5, 26),
            ("ForeArm", 7, 16),
            ("UpLeg", 9, 36),
            ("Leg", 11, 18),
            ("Foot", 13, 16),
        ]:
            add(side + k, start + i, tol * factor)
        add(side + "Hand", 62 - 21 * i, 13 * factor)
        if not back and not away:
            add("Eye" + side, 1 + i, 5.5 + 11 * profile)
        if profile < 0.3:
            for digit, finger in enumerate(
                ("Thumb", "Index", "Middle", "Ring", "Pinky")
            ):
                for j in (1, 3):
                    add(
                        side + "Hand" + finger + str(j),
                        42 - 21 * i + 4 * digit + 4 - j,
                        (13 if back else 8) * (1.6 if digit == 0 else 1),
                    )
    if not points:
        return np.empty((len(cam), 0))
    xy, _ = project(np.stack(points, 1), cam, ob.height)
    target = ob.points[indices]
    residual = (xy - target) * 1000 / np.array(tolerances)[None, :, None]
    return (residual / np.sqrt(1 + (residual[:1] / 2.8) ** 2)).reshape(len(cam), -1)


class TurnFit:
    def __init__(self, space, views):
        self.space = space
        self.views = views
        self.k = space.n + len(OPEN)
        self.chunk = {
            a.name: slice(self.k + 7 * i, self.k + 7 * i + 7)
            for i, a in enumerate(views)
        }
        self.mean = np.r_[
            np.zeros(space.n),
            np.array(list(OPEN.values()))[:, 0],
            np.concatenate([a.init for a in views]),
        ]
        self.std = np.r_[
            space.sigma,
            np.array(list(OPEN.values()))[:, 1],
            np.concatenate([a.sigma for a in views]),
        ]
        self.lower = np.full(len(self.mean), -2.95)
        self.upper = -self.lower
        self.lower[: space.n] = np.maximum(self.lower[: space.n], -1 / space.sigma)
        self.lower[:2] = -0.35 / space.sigma[:2]
        self.upper[: space.n] = np.minimum(self.upper[: space.n], 1 / space.sigma)
        for s in self.chunk.values():
            self.lower[s.start + 2] = max(
                self.lower[s.start + 2],
                (0.68 - self.mean[s.start + 2]) / self.std[s.start + 2],
            )
            self.lower[s.stop - 1] = -self.mean[s.stop - 1] / self.std[s.stop - 1]

    def stance(self, x):
        p = np.atleast_2d(x)
        return OpenPose(self.space, p[:, : self.space.n], p[:, self.space.n : self.k])

    def solve(
        self, mode="shape", initial=None, steps=24, vertices=None, *, sections=None
    ):
        # Pose and cameras can be refit with all shape coefficients frozen.
        start = {"shape": 0, "pose": self.space.n, "camera": self.k}[mode]
        curr = (
            np.zeros(len(self.mean))
            if initial is None
            else (initial - self.mean) / self.std
        )
        take = np.arange(start, len(curr))
        eps = 1.0e-4
        stencil = np.vstack([np.zeros_like(curr), np.eye(len(curr))[take]])
        trace = []
        for i in range(steps):
            params = self.mean + (curr + eps * stencil) * self.std
            st = self.stance(params)
            v = self.stance(params[0]).vertices()[0] if vertices is None else vertices
            errors = [(params[:, take] - self.mean[take]) / self.std[take]]
            if sections is not None and mode == "shape":
                errors.append(sections(st, v))
            for ob in self.views:
                cam = params[:, self.chunk[ob.name]]
                errors.append(landmarks(st, cam, ob) * (1.25 if i < 4 else 0.77))
                if i < 2 and initial is None:
                    continue
                tri, bary, n, d, w = ob.correspond(v, self.space.faces, cam[0])
                # One nearest vertex suffices for the small Jacobian perturbations.
                handles = tri[np.arange(len(tri)), bary.argmax(1)]
                ids, idx = np.unique(handles, return_inverse=True)
                vs = st.vertices(ids) if mode != "camera" else v[ids][None]
                xy, _ = project(vs, cam, ob.height)
                move = ((xy - xy[:1])[:, idx] * n).sum(2)
                width = max(0.012, 0.06 - i * 0.004)
                gain = 0.85 if abs(ob.yaw) % 90 == 0 else 0.60
                loss = np.sqrt(w / (1 + (d / width) ** 2)) * (gain / 0.019)
                errors.append((d + move) * loss)
            residual = np.column_stack(errors)
            J = (residual[1:] - residual[:1]) / eps
            A = J @ J.T
            step = np.linalg.solve(
                A + np.diag(0.012 * np.diag(A) + 0.15), -J @ residual[0]
            )
            curr[take] += (0.72 if i < 10 else 0.53) * np.clip(step, -1.3, 1.3)
            curr = np.clip(curr, self.lower, self.upper)
            trace.append(round(float(residual[0] @ residual[0]), 2))
        return self.mean + curr * self.std, trace
