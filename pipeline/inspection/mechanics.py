"""Motion in fixed surface regions, including residual travel around a hinge.

Millimetres and seconds. Patches are assigned once at bind. The moving frame
is computed from bones alone, never fitted to the skin being tested.
"""

from __future__ import annotations

import numpy as np
from .kinetics import area, center, length, support, percentile
from .dynamics import stretch


def anchor(region):
    """Proximal and distal bone for each material chart. At a hinge use
    the bisector of the two rotations pivoting about the distal head.
    """
    s, key = region.split("_", 1)
    if s not in ("left", "right"):
        raise ValueError("Check body side")
    side = s.title()
    joint = {
        "clavicle": "Shoulder",
        "deltoid": "Arm",
        "axilla": "Arm",
        "biceps": "Arm",
        "triceps": "Arm",
        "forearm": "ForeArm",
        "elbow_inner": "ForeArm",
        "elbow_outer": "ForeArm",
        "wrist": "Hand",
        "hand": "Hand",
        "digits": "Hand",
        "hip": "UpLeg",
        "thigh": "UpLeg",
        "hamstring": "UpLeg",
        "knee_front": "Leg",
        "knee_back": "Leg",
        "calf": "Leg",
        "shin": "Leg",
        "ankle": "Foot",
        "foot": "Foot",
        "heel": "Foot",
        "toes": "ToeBase",
    }
    upper = {
        "head": "Head",
        "neck": "Neck",
        "chin": "Head",
        "trapezius": "Spine2",
        "scapula": "Spine2",
        "chest": "Spine2",
        "back": "Spine2",
        "abdomen": "Spine",
        "lumbar": "Spine",
        "pelvis": "Hips",
        "seat": "Hips",
    }
    hinge = {
        "elbow_inner": "Arm",
        "elbow_outer": "Arm",
        "knee_front": "UpLeg",
        "knee_back": "UpLeg",
        "ankle": "Leg",
        "wrist": "ForeArm",
        "axilla": "Shoulder",
        "deltoid": "Shoulder",
    }
    if key in upper:
        return (upper[key],) * 2
    if key not in joint:
        raise ValueError("Unrecognised body chart " + region)
    return side + hinge.get(key, joint[key]), side + joint[key]


def rotation(x, y):
    if np.array_equal(x, y):
        return x
    # Shortest spherical midpoint for two rotation matrices.
    u, s, v = np.linalg.svd(x + y)
    q = u @ v
    if s.min() < 1.0e-6 or np.linalg.det(q) < 0:
        raise ValueError("Ambiguous hinge rotation")
    return q


def directions(p, tri):
    a, b, c = p[tri].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    return cross / np.maximum(length(cross)[:, None], 1.0e-12)


def floor_contact(rest, posed, tri, patches, scale=1.0):
    """Bilateral plant audit for an explicitly planted take. Report rest
    sole drift as well as current support. A floating foot is not support.
    """
    if not 0 < scale <= 2 or len(patches) != len(tri):
        raise ValueError("Check sole scale and patches")
    contacts = []
    result = {}
    if not np.isfinite(posed).all():
        raise ValueError("Non-finite pose")
    ground = rest[:, 1].min()
    for side in ["left", "right"]:
        ix = np.unique(
            tri[np.isin(patches, [side + "_" + k for k in ("heel", "foot", "toes")])]
        )
        if len(ix) < 3:
            raise ValueError("Missing sole")
        base = rest[ix, 1]
        on = ix[base <= base.min() + 2.0 * scale]
        cols = np.array([0, 2])
        drift = length((posed[on] - rest[on])[:, cols])
        height = posed[ix, 1] - ground
        near = ix[np.abs(height) <= 2.0 * scale]
        contacts.extend(near.tolist())
        result[side] = dict(
            slip=float(drift.max()),
            height=float(height.min()),
            travel=float(np.max(abs(posed[on, 1] - rest[on, 1]))),
            contact=int(len(near)),
            base=int(len(on)),
        )
    centroid, volume = center(posed, tri, posed.mean(axis=0))
    foot = support(posed, np.asarray(contacts, dtype=int), centroid)
    return dict(
        feet=result,
        center=centroid.tolist(),
        litres=volume,
        support=foot,
        floor=float(ground),
    )


class Regions:
    """Track local deformation and absolute motion on the original triangles."""

    def __init__(self, rest, tri, patches, joints, fps):
        self.rest = rest = np.array(rest, float)
        self.tri = tri = np.array(tri, int)
        if (
            rest.ndim != 2
            or rest.shape[1] != 3
            or tri.shape != (len(patches), 3)
            or tri.min() < 0
            or tri.max() >= len(rest)
            or not np.isfinite(rest).all()
            or not 1 <= fps <= 1000
        ):
            raise ValueError("Check material and timing")
        self.bind = {k: np.asarray(v[0], float).copy() for k, v in joints.items()}
        self.fps = float(fps)
        self.weight = area(rest, tri)
        if self.weight.min() < 1.0e-9:
            raise ValueError("Flat rest triangle")
        self.normals = directions(rest, tri)
        self.base = rest[tri].mean(1)
        self.regions = {}
        for tag in np.unique(patches):
            a, b = anchor(tag)
            if not (a in joints and b in joints):
                raise ValueError("Missing " + a + " or " + b)
            self.regions[str(tag)] = (np.flatnonzero(patches == tag), a, b)
        self.prev = self.vel = self.frame = None

    def add(self, frame, p, joints, rotations):
        p = np.asarray(p, dtype=float)
        if (
            not isinstance(frame, int)
            or self.frame is not None
            and frame != self.frame + 1
            or p.shape != self.rest.shape
            or not np.isfinite(p).all()
        ):
            raise ValueError("Changed point order, timing or support")
        q = p[self.tri].mean(1)
        state = stretch(self.rest, p, self.tri)
        n = directions(p, self.tri)
        move = length(q - self.base)
        local = np.zeros_like(q)
        turn = np.zeros(len(q))
        active = {k for ix, a, b in self.regions.values() for k in (a, b)}
        R = np.stack([rotations[k] for k in active])
        if (
            R.shape != (len(active), 3, 3)
            or not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=2.0e-5)
            or (np.linalg.det(R) <= 0).any()
        ):
            raise ValueError("Expected rigid bone frames")
        for ix, a, b in self.regions.values():
            r = rotation(rotations[a], rotations[b])
            c = np.asarray(joints[b][0])
            local[ix] = (q[ix] - c) @ r + self.bind[b] - self.base[ix]
            turn[ix] = np.rad2deg(
                np.arccos(np.clip(((n[ix] @ r) * self.normals[ix]).sum(1), -1.0, 1.0))
            )
        if not np.isfinite(local).all():
            raise ValueError("Lost joint")
        vel = None if self.prev is None else (local - self.prev) * self.fps
        acc = None if self.vel is None else length(vel - self.vel) * self.fps
        speed = None if vel is None else length(vel)
        self.frame = frame
        self.prev = local
        self.vel = vel
        offset = length(local)
        normal = (self.normals * local).sum(1)
        tangent = np.sqrt(np.maximum(0.0, offset**2 - normal**2))
        area_ratio = state[:, 2]
        low, high = state[:, :2].T
        result = {}
        for tag, (ix, a, b) in self.regions.items():
            w = self.weight[ix]
            weights = w / w.sum()

            def mean(x):
                return float(x[ix] @ weights)

            def upper(x):
                return float(percentile(x[ix], w, 0.97))

            def peaks(x):
                i = int(ix[x[ix].argmax()])
                return float(x[i]), i

            row = dict(
                travel=mean(move),
                relative=mean(offset),
                normal=mean(normal),
                slide=mean(tangent),
                turn=mean(turn),
                area=mean(area_ratio),
                compressed=float(weights @ (low[ix] < 0.5)),
                stretched=float(weights @ (high[ix] > 1.65)),
                short=float(percentile(low[ix], w, 0.03)),
                long=upper(high),
                largest=peaks(high),
                smallest=peaks(-low),
                offset=peaks(offset),
                p97=upper(offset),
                surface=float(w.sum()),
                bones=[a, b],
            )
            row["smallest"] = (-row["smallest"][0], row["smallest"][1])
            if speed is not None:
                row.update(speed=upper(speed), max_speed=peaks(speed))
            if acc is not None:
                row.update(acceleration=upper(acc), max_acceleration=peaks(acc))
            result[tag] = row
        return result, state, normal
