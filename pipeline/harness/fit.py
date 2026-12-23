"""Fit one rig to clothed design views. Joint and camera nuisance variables stay separate."""

import json
from pathlib import Path
import re
import time

import cv2
import numpy as np
from scipy.spatial import cKDTree
from base import unit
from harness.space import BodySpace
from harness.pose import Standing, POSTURE, CAMERA, ANGLES, project
from raster import raster

# Position of the corresponding joint in a frontal MediaPipe observation.
SITES = {
    "Arm": (11, 24),
    "ForeArm": (13, 17),
    "Hand": (15, 13),
    "UpLeg": (23, 36),
    "Leg": (25, 21),
    "Foot": (27, 16),
}
FACE_SITES = {747: (152, 8), 294: (4, 7), 474: (13, 8), 133: (168, 8)}
LIMBS = ["Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot"]


def edges(mask):
    image = mask.astype("u1")
    xy = np.stack(np.where(image > cv2.erode(image, np.ones((3, 3), "u1")))[::-1], 1)
    sm = cv2.GaussianBlur(image.astype("f"), (0, 0), 2.1)
    dy, dx = np.gradient(sm)
    normal = unit(np.stack([-dx[xy[:, 1], xy[:, 0]], dy[xy[:, 1], xy[:, 0]]], 1))
    return xy, normal


def tree(xy, n):
    return cKDTree(np.column_stack([xy, n * 0.035]))


def zones(description, y):
    # A garment is an outer limit. Downweight depths hidden by loose fabric.
    s = description["outfit"].lower()
    layers = bool(re.search("coat|jacket|loose|blouse|knit", s))
    fitted = bool(re.search("legging|tank|shorts|swim|stretch", s))
    skirt = bool(re.search("skirt|dress", s))
    ease = np.where(y > 0.46, 0.017, 0.011)
    trust = np.ones(len(y))
    if fitted:
        ease[:] = 0.003
    if layers:
        ease[y > 0.43] = 0.030
        trust[y > 0.43] = 0.35
    if skirt:
        band = (y > 0.16) & (y < 0.60)
        trust[band] = 0.035
    # Mouth, eyes and chin constrain head shape independently of hair.
    trust[y > 0.837] = 0
    trust[y < 0.082] = 0.12
    return ease, trust


class Observation:
    def __init__(self, folder, description, name):
        self.name = name
        self.angle = ANGLES[name]
        self.height = description["height"]
        self.design = description
        with np.load(Path(folder) / (name + ".npz"), allow_pickle=False) as data:
            if str(data["source"]) != description["source"]:
                raise ValueError("Reference checksum changed")
            self.mask = data["mask"]
            h, w = self.mask.shape
            self.centre = np.array(
                [w / 2, (description["top"] + description["sole"]) / 2]
            )
            self.pitch = self.height / (description["sole"] - description["top"])
            self.pose = self.metric(data["pose"][:, :2])
            self.face = self.metric(data["face"])
            self.visible = data["pose"][:, 2]
        self.s = 820 / h
        self.sz = (round(w * self.s), 820)
        self.small = cv2.resize(
            self.mask.astype("u1"), self.sz, interpolation=cv2.INTER_NEAREST_EXACT
        )
        xy, self.n = edges(self.small)
        self.xy = self.metric((xy + 0.5) / self.s - 0.5)
        self.tree = tree(self.xy, self.n)

    def metric(self, xy):
        return (xy - self.centre) * [self.pitch, -self.pitch]

    def pixels(self, xy):
        return (xy / [self.pitch, -self.pitch] + self.centre + 0.5) * self.s - 0.5

    def contour(self, space, xyz, camera):
        uv, z = project(xyz, camera, self.angle, self.height)
        raw = np.column_stack([self.pixels(uv[0]), z[0]])
        hit, bary, _ = raster(raw, space.faces, *self.sz)
        mask = hit >= 0
        px, n = edges(mask)
        xy = self.metric((px + 0.5) / self.s - 0.5)
        return px, xy, n, mask, hit, bary

    def constraints(self, space, xyz, camera):
        px, xy, n, mask, hit, bary = self.contour(space, xyz, camera)
        if not len(px):
            raise ValueError("Character outside camera bounds")
        # Forward and reverse matches distinguish clothing gaps from outer edges.
        _, ref = self.tree.query(np.column_stack([xy, n * 0.035]))
        _, inverse = tree(xy, n).query(np.column_stack([self.xy, self.n * 0.035]))
        ids = np.r_[np.arange(len(px)), inverse]
        target = np.r_[ref, np.arange(len(self.xy))]
        keep = np.linspace(0, len(ids) - 1, 620, dtype=int)
        ids, target = ids[keep], target[keep]
        cos = (n[ids] * self.n[target]).sum(1)
        level = 0.5 + self.xy[target, 1] / self.height
        ease, trust = zones(self.design, level)
        weight = trust * np.clip(cos, 0.0, 1.0)
        take = weight > 0
        ids, target = ids[take], target[take]
        normal = self.n[target]
        shift = xy[ids] - self.xy[target]
        offset = (shift * normal).sum(1) + ease[take]
        # Posed points outside the outline receive full weight even under a coat.
        w = np.where(offset > ease[take], np.clip(cos[take], 0, 1), weight[take])
        u, v = px[ids].T
        bc = bary[v, u]
        tri = space.faces[hit[v, u]]
        handle = tri[
            np.arange(len(tri)), np.column_stack([1 - bc.sum(1), bc]).argmax(1)
        ]
        return handle, normal, offset, w


def prior(space, spec):
    config = spec["build"].lower()
    means = np.zeros(space.n)
    if re.search("heavyweight|powerfully|muscular|athlete", config):
        means[space.names.index("Muscle")] = 0.72
    if re.search("obese|heavyset|very large", config):
        means[space.names.index("Mass")] = 0.83
    return np.column_stack([means, space.sigma])


def landmark_errors(st, cam, obs):
    pts = []
    target = []
    uncertainty = []

    def add(pos, xy, tol):
        pts.append(pos)
        target.append(xy)
        uncertainty.append(tol)

    for i, side in enumerate(("Left", "Right")):
        for name, (k, tol) in SITES.items():
            if obs.name == "front":
                add(st.centres[side + name], obs.pose[k + i], tol)
        if obs.name == "front":
            add(st.centres["Eye" + side], obs.face[473 if i == 0 else 468], 5)
    if obs.name == "front":
        verts = st.vertices(list(FACE_SITES))
        for t, (index, tol) in enumerate(FACE_SITES.values()):
            add(verts[:, t], obs.face[index], tol)
    else:
        for name, (k, tol) in SITES.items():
            p = (st.centres["Left" + name] + st.centres["Right" + name]) * 0.5
            add(p, obs.pose[k : k + 2].mean(0), max(27, tol * 1.6))
        add(st.centres["Head"], obs.pose[7:9].mean(0), 34)
    pred, _ = project(np.stack(pts, 1), cam, obs.angle, obs.height)
    return (
        (pred - np.array(target)) * 1000 / np.array(uncertainty)[None, :, None]
    ).reshape(len(cam), -1)


class Fitter:
    def __init__(self, path):
        self.path = Path(path)
        self.spec = json.loads((self.path / "design.json").read_text())
        self.space = BodySpace(self.spec)
        self.observations = [
            Observation(path, self.spec, n) for n in self.spec["views"]
        ]
        self.vars = self.space.names + list(POSTURE)
        self.cams = {}
        for obs in self.observations:
            self.cams[obs.name] = slice(len(self.vars), len(self.vars) + len(CAMERA))
            self.vars.extend(obs.name + " " + n for n in CAMERA)
        self.mean, self.sigma = np.vstack(
            [
                prior(self.space, self.spec),
                list(POSTURE.values()),
                *(list(CAMERA.values()) for _ in self.observations),
            ]
        ).T
        self.lower = np.full(len(self.mean), -3.0)
        self.upper = np.full(len(self.mean), 3.0)
        n = self.space.n
        self.lower[:n] = (-1.05 - self.mean[:n]) / self.sigma[:n]
        self.upper[:n] = (1.05 - self.mean[:n]) / self.sigma[:n]
        self.lower[:2] = (-0.48 - self.mean[:2]) / self.sigma[:2]
        for s in self.cams.values():
            self.lower[s.stop - 1] = -1.85

    def forward(self, params, frame=True):
        return Standing(
            self.space,
            params[:, : self.space.n],
            params[:, self.space.n : self.space.n + len(POSTURE)],
            frame,
        )

    def solve(self, mode, init=None, steps=18):
        t = time.monotonic()
        frame = mode != "harness"
        free = np.arange(0 if mode == "fit" else self.space.n, len(self.vars))
        curr = (
            np.zeros(len(self.vars))
            if init is None
            else (init - self.mean) / self.sigma
        )
        if mode != "fit":
            curr[: self.space.n] = (
                -self.mean[: self.space.n] / self.sigma[: self.space.n]
            )
        history = []
        for i in range(steps):
            raw = self.mean + self.sigma * curr
            eps = 1e-4
            params = self.mean + self.sigma * (
                curr + eps * np.vstack([np.zeros_like(curr), np.eye(len(curr))[free]])
            )
            st = self.forward(params, frame)
            shape = self.forward(raw[None, :], frame).vertices()
            errors = [(params[:, free] - self.mean[free]) / self.sigma[free]]
            for ob in self.observations:
                cam = params[:, self.cams[ob.name]]
                errors.append(landmark_errors(st, cam, ob))
                if i < 3 and init is None:
                    continue
                ids, n, d, w = ob.constraints(self.space, shape, cam[:1])
                query, idx = np.unique(ids, return_inverse=True)
                xy, _ = project(st.vertices(query), cam, ob.angle, ob.height)
                move = ((xy - xy[:1])[:, idx] * n).sum(-1)
                width = max(0.015, 0.065 - i * 0.005)
                weight = np.sqrt(w / (1 + (d / width) ** 2))
                errors.append((d + move) * weight / 0.021)
            residual = np.column_stack(errors)
            jac = (residual[1:] - residual[:1]) / eps
            history.append(round(float(np.linalg.norm(residual[0])), 3))
            normal = jac @ jac.T
            step = np.linalg.solve(
                normal + 0.16 * np.diag(normal.diagonal()), -jac @ residual[0]
            )
            gain = 0.82 if i < 9 else 0.52
            curr[free] += np.clip(step, -1.25, 1.25) * gain
            curr = np.clip(curr, self.lower, self.upper)
        answer = curr * self.sigma + self.mean
        return answer, dict(
            seconds=round(time.monotonic() - t, 3),
            residuals=history,
            parameters=dict(zip(self.vars, answer.tolist())),
        )

    def run(self):
        results = dict(source=self.spec["source"])
        p = None
        for method in ("harness", "frame", "fit"):
            p, results[method] = self.solve(method, None if method != "fit" else p)
            print(
                self.path.name,
                method,
                results[method]["seconds"],
                results[method]["residuals"],
                flush=True,
            )
        (self.path / "fit.json").write_text(json.dumps(results, indent=2) + "\n")
        return results
