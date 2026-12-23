"""Evaluate the same fixed-weight harness for standing photos and the Blender fit.

Rows in a batch can be individual shape/pose perturbations. All arm/leg
direction parameters are in the photo stance, never baked into the rest cage.
"""

import numpy as np
from scipy.spatial.transform import Rotation
from base import unit
from harness.space import BODY

IDENTITY = np.eye(3)
SIDES = ("Left", "Right")
# Values are offsets per metre down. A slight bend is the relaxed arm prior.
POSTURE = {
    "left arm": (0.16, 0.095),
    "right arm": (0.16, 0.095),
    "left forearm": (0.05, 0.085),
    "right forearm": (0.05, 0.085),
    "elbow back": (-0.12, 0.10),
    "wrist forward": (0.18, 0.13),
    "left thigh": (0.045, 0.075),
    "right thigh": (0.045, 0.075),
    "left shank": (0.025, 0.065),
    "right shank": (0.025, 0.065),
    "foot yaw": (8, 6),
    "hand yaw": (0, 12),
    "head pitch": (0, 3),
    "back pitch": (0, 2.4),
}
# Camera scale maps a design height to the observed hair-to-sole interval.
# Offset from the centre of the frame is in metres on the sensor plane.
CAMERA = {
    "centre": (0, 0.026),
    "rise": (-0.002, 0.021),
    "scale": (0.968, 0.018),
    "pitch": (0, 2),
    "yaw": (0, 2.6),
    "range": (5.0, 1.35),
}
ANGLES = {"front": 0, "profile": -90, "angle": -45, "back": -180}


def apply(R, x):
    return (R @ x[..., None])[..., 0]


def align(before, after):
    a = unit(before)
    b = unit(after)
    k = b[:, :, None] * a[:, None, :] - a[:, :, None] * b[:, None, :]
    return (
        IDENTITY + k + (k @ k) / np.maximum(0.001, 1 + (a * b).sum(-1))[:, None, None]
    )


def axis(angle, key):
    return Rotation.from_euler(key, angle[:, None], degrees=True).as_matrix()


def project(points, camera, angle, height):
    x, y, scale, pitch, yaw, distance = camera.T
    r = axis(pitch, "x") @ axis(yaw + angle, "y")
    xyz = (points - [0, height * 0.5, 0]) @ r.transpose(0, 2, 1)
    xy = (
        xyz[:, :, :2]
        * ((scale * distance)[:, None] / (distance[:, None] - xyz[:, :, 2]))[:, :, None]
    )
    return xy + np.stack([x, y], -1)[:, None, :], xyz[:, :, 2]


class Standing:
    def __init__(self, space, shapes, posture, frame=True):
        self.space = space
        self.posture = posture
        self.mix = np.column_stack(
            [np.ones(len(shapes)), np.full(len(shapes), float(frame)), shapes]
        )
        self.base = (self.mix[:1] @ space.full).reshape(-1, 3)
        lowest = self.base[:BODY, 1].argmin()
        highest = self.base[:BODY, 1].argmax()
        self.ground = self.mix @ space.modes[:, lowest, 1]
        self.gain = space.height / (self.mix @ space.modes[:, highest, 1] - self.ground)
        centres = self.metric(space.regressed)
        self.rest = dict(zip(space.bones, centres.transpose(1, 0, 2)))
        self.transforms = self.pose()
        self.centres = {}
        slots = {}
        ids = []
        for name in space.bones:
            anchor = name
            while anchor not in self.transforms:
                anchor = space.parents[anchor]
            r, t = self.transforms[anchor]
            self.centres[name] = apply(r, self.rest[name]) + t
            if name not in ("EyeLeft", "EyeRight"):
                ids.append(slots.setdefault(anchor, len(slots)))
        self.L = space.skin @ np.eye(len(slots))[ids]
        self.affine = np.stack(
            [
                np.concatenate(
                    [self.transforms[a][0], self.transforms[a][1][:, :, None]], 2
                )
                for a in slots
            ],
            1,
        )

    def metric(self, values):
        v = (self.mix @ values.reshape(len(self.mix.T), -1)).reshape(
            len(self.mix), -1, 3
        )
        v[:, :, 1] -= self.ground[:, None]
        return v * self.gain[:, None, None]

    def vertices(self, ids=None):
        if ids is None:
            ids = np.arange(BODY)
        if len(self.mix) == 1:
            raw = (
                self.base[None, ids, :] - np.array([0, self.ground[0], 0])
            ) * self.gain[0]
        else:
            raw = self.metric(self.space.modes[:, ids, :])
        t = (self.L[ids] @ self.affine.reshape(len(raw), self.L.shape[1], 12)).reshape(
            len(raw), len(ids), 3, 4
        )
        return apply(t[:, :, :, :3], raw) + t[:, :, :, 3]

    def pose(self):
        params = self.posture.T
        n = len(self.mix)
        transforms = {"Hips": (np.broadcast_to(IDENTITY, (n, 3, 3)), np.zeros((n, 3)))}

        def put(name, world, parent="Hips"):
            p = self.rest[name]
            r, d = transforms[parent]
            transforms[name] = world, apply(r - world, p) + d

        back = axis(params[13], "x")
        put("Spine", back)
        put("Head", axis(params[12], "x"), "Spine")
        ones = np.ones(n)

        def towards(start, end, goal, r):
            source = self.rest[end] - self.rest[start]
            return align(apply(r, source), np.stack(goal, 1)) @ r

        for i, s in enumerate(SIDES):
            sign = 1 - 2 * i
            arm, elbow, wrist = [s + k for k in ("Arm", "ForeArm", "Hand")]
            r = towards(arm, elbow, [sign * params[i], -ones, params[4]], back)
            put(arm, r, "Spine")
            lower = towards(elbow, wrist, [sign * params[2 + i], -ones, params[5]], r)
            put(elbow, lower, arm)
            hand = towards(
                wrist,
                s + "HandMiddle2",
                [-sign * 0.08 * ones, -ones, 0.06 * ones],
                lower,
            )
            put(wrist, axis(sign * params[11], "y") @ hand, elbow)
            hip, knee, ankle = [s + k for k in ("UpLeg", "Leg", "Foot")]
            thigh = towards(
                hip,
                knee,
                [sign * params[6 + i], -ones, 0.055 * ones],
                transforms["Hips"][0],
            )
            put(hip, thigh)
            shank = towards(
                knee, ankle, [sign * params[8 + i], -ones, -0.077 * ones], thigh
            )
            put(knee, shank, hip)
            put(ankle, axis(sign * params[10], "y"), knee)
        return transforms
