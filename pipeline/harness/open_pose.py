"""An open palm is a full frame constraint, not just a wrist position.

Work in the character's metric Y-up frame. Compute the palm twist from the
metacarpals and distribute it across the upper and lower arm. Skeleton tips
and facial attachments can follow the same world transforms as the cage.
"""

import numpy as np
from scipy.spatial.transform import Rotation
from base import unit
from harness.pose import Standing, align, apply, axis, IDENTITY, SIDES
from harness.space import BODY, joints

OPEN = {
    "arm": (0.31, 0.1),
    "forearm": (0.51, 0.12),
    "arm depth": (-0.087, 0.14),
    "forearm depth": (0.18, 0.16),
    "thigh": (-0.043, 0.05),
    "shank": (-0.038, 0.052),
    "knee depth": (0.063, 0.06),
    "shank depth": (-0.085, 0.06),
    "foot yaw": (12, 9),
    "hand yaw": (0, 14),
    "hand slope": (0.32, 0.14),
    "hand depth": (0.03, 0.16),
    "head pitch": (0, 4),
    "back pitch": (0, 3),
    "palm fan": (1.0, 0.28),
    "thumb": (0, 10),
    "head depth": (0.0, 0.015),
}
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def frame(down, across):
    y = unit(down)
    z = unit(np.cross(across, y))
    return np.stack((np.cross(y, z), y, z), axis=-1)


def twist(axis, angle):
    return Rotation.from_rotvec(unit(axis) * angle[:, None]).as_matrix()


def turn(axis, x, y):
    a = unit(axis)
    normal = unit(np.cross(a, x))
    return np.arctan2(np.sum(normal * y, 1), np.sum(np.cross(normal, a) * y, 1))


class OpenPose(Standing):
    def pose(self):
        (
            arm,
            lower,
            back,
            zarm,
            thigh,
            shin,
            knee,
            ankle,
            foot,
            yaw,
            slope,
            depth,
            head,
            bend,
            fan,
            thumb,
            reach,
        ) = self.posture.T
        n = len(arm)
        one = np.ones(n)
        origin = np.zeros((n, 3))
        trans = {"Hips": (np.broadcast_to(IDENTITY, (n, 3, 3)), origin)}

        def put(name, R, parent="Hips", move=0):
            left, t = trans[parent]
            trans[name] = R, apply(left - R, self.rest[name]) + t + move

        def bone(a, b):
            return self.rest[b] - self.rest[a]

        def direct(start, end, x, z, initial):
            desired = np.column_stack([x, -one, z])
            return align(apply(initial, bone(start, end)), desired) @ initial

        trunk = axis(bend, "x")
        put("Spine", trunk)
        put("Head", axis(head, "x"), "Spine", reach[:, None] * [0, 0, 1])
        for i, s in enumerate(SIDES):
            side = 1 - 2 * i
            a, e, w = [s + key for key in ("Arm", "ForeArm", "Hand")]
            r = direct(a, e, side * arm, back, trunk)
            q = direct(e, w, side * lower, zarm, r)
            # Map the palm basis onto a spread A stance, both thumbs outward.
            ray = bone(w, w + "Middle1")
            lateral = bone(w + "Pinky1", w + "Index1")
            start = frame(ray, lateral)
            f = unit(np.column_stack([side * slope, -one, depth]))
            end = frame(
                f, apply(axis(side * yaw, "y"), np.tile([side, 0.0, 0.0], (n, 1)))
            )
            hand = end @ start.transpose(0, 2, 1)
            roll = turn(apply(q, bone(e, w)), apply(q, lateral), apply(hand, lateral))
            # Do not put an entire supination into the wrist crease.
            put(a, twist(apply(r, bone(a, e)), 0.32 * roll) @ r, "Spine")
            put(e, twist(apply(q, bone(e, w)), 0.86 * roll) @ q, a)
            put(w, hand, e)
            for name, spread in zip(FINGERS, (0.0, 0.115, 0.0, -0.105, -0.24)):
                k = w + name
                if name == "Thumb":
                    rot = twist(end[:, :, 2], np.deg2rad(thumb)) @ hand
                    put(k + "1", rot, w)
                    continue
                aim = f + end[:, :, 0] * (spread * fan)[:, None]
                # Ease the default flexion to an open rest without flattening the arc.
                for j in (1, 2):
                    d = apply(hand, bone(k + str(j), k + str(j + 1)))
                    r = align(d, unit(aim + 0.16 * unit(d))) @ hand
                    put(k + str(j), r, w if j == 1 else k + "1")
            hip, leg, heel = [s + key for key in ("UpLeg", "Leg", "Foot")]
            u = direct(hip, leg, side * thigh, knee, trans["Hips"][0])
            v = direct(leg, heel, side * shin, ankle, u)
            put(hip, u)
            put(leg, v, hip)
            put(heel, axis(side * foot, "y"), leg)
        return trans

    def matrices(self):
        out = {}
        for name in self.space.bones:
            pivot = name
            while pivot not in self.transforms:
                pivot = self.space.parents[pivot]
            r, t = self.transforms[pivot]
            out[name] = (r[0], t[0])
        return out

    def single(self):
        if len(self.mix) != 1:
            raise ValueError("Request one rest state")
        rest = self.space.geometry(self.mix[0, 2:], bool(self.mix[0, 1]))
        trans = self.matrices()
        seg = {
            k: np.asarray([p, q]) @ trans[k][0].T + trans[k][1]
            for k, (p, q) in joints(rest).items()
        }
        # Keep bones joined when the head has translated relative to the neck.
        seg["Neck"][1] = seg["Head"][0]
        v = self.vertices()[0]
        if v.shape != (BODY, 3) or not np.isfinite(v).all():
            raise ValueError("Invalid stance")
        return v, seg
