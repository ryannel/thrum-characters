"""Original internal kinematic tests. Curves are identical across all eight binds."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin, sqrt, pi, radians
from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from .rig import SIDES, FINGERS, UP, FWD, LEFT, norm, unit, smooth

ACTIONS = ("rise", "reach", "twist", "walk", "sit")
FPS = 60
FRAME = {name: 1 + (FPS + 1) * i for i, name in enumerate(ACTIONS)}
LAST = (FPS + 1) * len(ACTIONS)
I = np.eye(3)


@lru_cache(maxsize=64)
def _curve(keys):
    return PchipInterpolator(*np.asarray(keys).T)


def curve(u, *keys):
    return float(_curve(keys)(u))


def rotate(axis, angle):
    return Rotation.from_rotvec(radians(angle) * unit(axis)).as_matrix()


def rx(angle):
    return rotate(LEFT, angle)


def ry(angle):
    return rotate(UP, angle)


def rz(angle):
    return rotate(FWD, angle)


def between(a, b, t):
    delta = Rotation.from_matrix(a.T @ b).as_rotvec()
    return a @ Rotation.from_rotvec(t * delta).as_matrix()


def along(down, front=FWD):
    y = -unit(down)
    x = unit(np.cross(y, front))
    z = np.cross(x, y)
    return np.column_stack((x, y, z))


@dataclass
class Control:
    alpha: float = 3.5    # anterior thigh angle from plumb
    beta: float = -3.5    # anterior shin angle from plumb
    pelvis: float = 0.
    lean: float = 0.
    yaw: float = 0.
    nod: float = 0.
    gaze: float = 0.
    lift: float = 0.
    abd: float = 13.
    swing: float = 1.
    bend: float = 17.
    roll: float = 0.
    twist: float = 0.
    squeeze: float = .15
    step: float | None = None


def controls(action, u):
    c = Control()
    if action in ("rise", "sit"):
        # Rise and sit have different trajectories and timing. Pelvis shifts
        # anteriorly before extension, and settles posteriorly at contact.
        a = u if action == "rise" else 1 - u
        if action == "rise":
            c.alpha = curve(a, (0, 85), (.24, 79), (.5, 50), (.79, 10), (1, 3.5))
            c.beta = curve(a, (0, -7), (.16, -9), (.34, -19), (.55, -17), (1, -3.5))
            c.lean = curve(a, (0, 8), (.32, 38), (.6, 25), (.9, 0), (1, 0))
            c.pelvis = curve(a, (0, 1), (.31, 17), (.58, 12), (.88, 0), (1, 0))
        else:
            c.alpha = curve(a, (0, 85), (.09, 86), (.22, 79), (.7, 17), (1, 3.5))
            c.beta = curve(a, (0, -7), (.12, -9), (.47, -22), (1, -3.5))
            c.lean = curve(a, (0, 8), (.23, 31), (.59, 24), (1, 0))
            c.pelvis = curve(a, (0, 1), (.3, 14), (.72, 7), (1, 0))
        c.nod = .46 * c.lean
        c.abd = curve(a, (0, 21), (.45, 24), (1, 13))
        c.swing = curve(a, (0, 11), (.39, 38), (.76, -6), (1, 1))
        c.bend = curve(a, (0, 36), (.32, 26), (.71, 23), (1, 17))
        c.twist = curve(a, (0, 38), (.41, 52), (1, 0))
        c.squeeze = curve(a, (0, .13), (.6, .05), (1, .15))
    elif action == "reach":
        f = smooth(.02, .94, u)
        c.abd = 13 + 146 * f
        c.lift = 33 * smooth(.21, 1., f)
        c.swing = 1 + 16 * sin(f * pi) + 10 * f
        c.roll = 14 * f
        c.bend = 17 + 27 * sin(pi * f) - 7 * f
        c.twist = -20 * f
        c.lean = -5 * f
        c.nod = -19 * f
        c.squeeze = .15 * (1 - f)
    elif action == "twist":
        f = smooth(.02, .96, u)
        c.abd, c.swing, c.bend = 19, 2, 79
        c.twist = -50 + 121 * f
        c.squeeze = .05 + .74 * sin(f * pi)
        c.nod = 12
    elif action == "walk":
        c.step = u
        c.yaw = 5 * cos(2 * pi * u)
        c.lean = 4
        c.nod = 1 + 1.5 * sin(4 * pi * u)
        # Clear the upper-arm sweep on the broad build through counter-yaw.
        c.abd = 14
        c.squeeze = .19
    else:
        raise ValueError(f"Unknown action {action}")
    return c


def _step_targets(rig, u):
    # Over one cycle, each ankle is completely fixed through its supporting
    # half-cycle and then advances by two steps. The direct reach limit
    # accounts for differing femur:tibia ratios. No moving treadmill ground.
    h, j = rig.h, rig.j
    step = h * .264
    forward = (2 * u - .5) * step
    hip = np.array([.012 * h * sin(2 * pi * u), 0., forward])
    ankle = {}
    for side, sign in SIDES.items():
        phase = u if sign == 1 else u + .5
        t = (phase % 1.) * 2 - 1
        progress = smooth(0., 1., t)
        clearance = h * .035 * sin(pi * np.clip(t, 0, 1)) ** 1.5
        advance = (int(phase) * 2 + progress * 2 - int(sign < 0)) * step
        ankle[side] = np.array([sign * h * .055, j[side + "Foot"][1] + clearance, advance])
    length = rig.length("LeftUpLeg") + rig.length("LeftLeg")
    heights = []
    for side, sign in SIDES.items():
        lateral = ankle[side][0] - hip[0] - j[side + "UpLeg"][0]
        depth = ankle[side][2] - forward
        heights.append(sqrt((length - .003 * h) ** 2 - lateral ** 2 - depth ** 2) + ankle[side][1])
    hip[1] = min(heights) - .009 * h * (.5 - .5 * cos(4 * pi * u))
    return hip, ankle


def leg_targets(rig, c):
    h, j = rig.h, rig.j
    l1 = rig.length("LeftUpLeg")
    l2 = rig.length("LeftLeg")
    if c.step is None:
        a, b = radians(c.alpha), radians(c.beta)
        x = h * .079
        sinx = (x - j["LeftUpLeg"][0]) / (l1 + l2)
        sx = sqrt(1 - sinx ** 2)
        hip = np.array([0., j["LeftFoot"][1] + sx * (l1 * cos(a) + l2 * cos(b)),
                        -sx * (l1 * sin(a) + l2 * sin(b))])
        ankle = {s: np.array([sign * x, j[s + "Foot"][1], 0.]) for s, sign in SIDES.items()}
    else:
        hip, ankle = _step_targets(rig, c.step)
    leg = {}
    for side, sign in SIDES.items():
        top = hip + (j[side + "UpLeg"] - j["Hips"])
        d = ankle[side] - top
        r = norm(d)
        axis = d / r
        along_d = (r * r + l1 * l1 - l2 * l2) / (2 * r)
        height = sqrt(max(0., l1 * l1 - along_d ** 2))
        knee_axis = unit(FWD + .07 * sign * LEFT)
        knee_axis = unit(knee_axis - axis * (axis @ knee_axis))
        knee = top + along_d * axis + height * knee_axis
        leg[side] = top, knee, ankle[side]
    return hip, leg


def matrices(rig, action, u):
    """Return world-space skin transforms, in rig.names order."""
    c = controls(action, u)
    hip, leg = leg_targets(rig, c)
    rotations = {"Hips": rx(c.pelvis)}
    for k, fraction in zip(("Spine", "Spine1", "Spine2"), (.32, .67, 1.)):
        rotations[k] = ry(-c.yaw * fraction) @ rx(c.pelvis + fraction * (c.lean - c.pelvis))
    rotations["Head"] = ry(c.gaze) @ rx(c.nod)
    rotations["Neck"] = between(rotations["Spine2"], rotations["Head"], .5)
    for side, sign in SIDES.items():
        def key(name):
            return side + name

        def p(name):
            return rig.j[key(name)]

        def r(name):
            return rotations[key(name)]

        top, knee, foot = leg[side]
        rotations[key("UpLeg")] = along(knee - top) @ along(p("Leg") - p("UpLeg")).T
        rotations[key("Leg")] = along(foot - knee) @ along(p("Foot") - p("Leg")).T
        rotations[key("Foot")] = I
        rotations[key("ToeBase")] = I

        rotations[key("Shoulder")] = rotations["Spine2"] @ rz(sign * c.lift)
        swing, bend = c.swing, c.bend
        if c.step is not None:
            swing += -15 * sign * cos(2 * pi * c.step)
            bend += 8 + 9 * sin(2 * pi * c.step) * sign
        # Global upper-arm direction and the forearm's palm orientation are
        # targeted independently. An A-pose with half-bent elbows is not rest
        # motion, so no candidate receives its native elbow bend as a bonus.
        base = ry(-c.yaw) @ rz(sign * c.abd) @ rx(-swing)
        arm_t = base @ ry(sign * c.roll)
        arm_bind = along(p("ForeArm") - p("Arm"))
        palm = p("HandIndex1") - p("HandPinky1")
        fore_bind = along(p("Hand") - p("ForeArm"), palm)
        lower_t = arm_t @ rx(-bend)
        rotations[key("Arm")] = base @ arm_bind.T
        rotations[key("ArmTwist")] = arm_t @ arm_bind.T
        rotations[key("ForeArm")] = lower_t @ fore_bind.T
        rotations[key("ForeArmTwist1")] = lower_t @ ry(-sign * .34 * c.twist) @ fore_bind.T
        rotations[key("ForeArmTwist2")] = lower_t @ ry(-sign * .72 * c.twist) @ fore_bind.T
        rotations[key("Hand")] = lower_t @ ry(-sign * c.twist) @ fore_bind.T
        for digit, multiplier in zip(FINGERS, (.36, .86, 1., 1.08, 1.15)):
            for idx, angle in enumerate((28., 77., 102.), 1):
                axis = -sign * palm
                if digit == "Thumb":
                    axis = unit(p("Hand") - p("HandMiddle1")) * sign
                rotations[key("Hand" + digit + str(idx))] = (
                    r("Hand") @ rotate(axis, multiplier * angle * c.squeeze)
                )

        for part in ("UpLeg", "Leg"):
            rotations[key(part + "Twist")] = r(part)
        for part, parent, fraction in (
            ("UpLeg", "Hips", .45), ("Leg", key("UpLeg"), .50),
            ("Arm", key("Shoulder"), .47), ("ForeArm", key("ArmTwist"), .5),
        ):
            rotations[key(part + "Bend")] = between(rotations[parent], r(part), fraction)

    transforms = {}
    for name in rig.names:
        parent = rig.parents[name]
        pivot = rig.j[name]
        origin = hip if parent is None else transforms[parent] @ np.r_[pivot, 1.]
        rotation = rotations[name]
        transforms[name] = np.column_stack((rotation, origin - rotation @ pivot))
    return np.stack(list(transforms.values()))


def position(rig, transforms, joint):
    return transforms[rig.index(joint)] @ np.r_[rig.j[joint], 1.]


def evaluate(rig, transforms):
    affine = (rig.weights @ transforms.reshape(-1, 12)).reshape(-1, 3, 4)
    return np.einsum("nij,nj->ni", affine[:, :, :3], rig.source.v) + affine[:, :, 3]
