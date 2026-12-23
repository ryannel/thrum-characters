"""Plant both feet during a bend, reach, glance and return to the modelling pose."""

import numpy as np
from base import unit, ramp
from take import between, axis

FPS = 24
SECONDS = 6
END = FPS * SECONDS + 1


def performance(j, t):
    # All rotations are relative to parent motion, in world rest axes.
    stretch = ramp(0.15, 1.7, t) * ramp(3.2, 2.1, t)
    crouch = ramp(2.35, 3.98, t) * ramp(5.85, 4.35, t)
    look = ramp(0.15, 1.0, t) * ramp(3.2, 2.25, t)
    twist = 26 * stretch - 9 * crouch
    pitch = 6 * stretch + 23 * crouch
    rot = {
        "Spine": axis(0.44 * pitch) * axis(0.31 * twist, "y"),
        "Spine1": axis(0.40 * pitch) * axis(0.36 * twist, "y"),
        "Spine2": axis(0.16 * pitch) * axis(0.33 * twist, "y"),
        "Neck": axis(-pitch * 0.5) * axis(10 * look, "y"),
        "Head": axis(-pitch * 0.45 - 8 * look) * axis(8 * look, "y"),
        "EyeLeft": axis(-3 * look) * axis(6 * look, "y"),
        "EyeRight": axis(-3 * look) * axis(6 * look, "y"),
    }
    length = sum(
        np.linalg.norm(j["Left" + a] - j["Left" + b])
        for a, b in (("UpLeg", "Leg"), ("Leg", "Foot"))
    )
    shift = length * np.array(
        [
            0.055 * stretch,
            -0.023 * stretch - 0.26 * crouch,
            0.026 * stretch - 0.164 * crouch,
        ]
    )
    for sign, side in [(1, "Left"), (-1, "Right")]:
        hip, knee, ankle = [j[side + k] for k in ("UpLeg", "Leg", "Foot")]
        a, b = np.linalg.norm(knee - hip), np.linalg.norm(ankle - knee)
        chord = ankle - hip - shift
        u = unit(chord)
        reach = min(np.linalg.norm(chord), a + b - 1.0e-7)
        along = (a * a + reach**2 - b * b) / (2 * reach)
        # Match the original bend plane at rest, smoothly turn toward the toes.
        init = unit(ankle - hip)
        pole0 = unit(knee - hip - init * ((knee - hip) @ init))
        amount = np.clip(stretch * 0.5 + crouch, 0, 1)
        pole = pole0 * (1 - amount) + amount * np.array([0.25 * sign, 0, 1])
        upper = u * along + unit(pole - u * (pole @ u)) * np.sqrt(
            max(0, a * a - along * along)
        )
        thigh = between(knee - hip, upper)
        shin = between(ankle - knee, reach * u - upper)
        rot[side + "UpLeg"] = thigh
        rot[side + "Leg"] = thigh.inv() * shin
        rot[side + "Foot"] = shin.inv()
        lift = (1.0 if sign > 0 else 0.13) * stretch
        other = (1.0 if sign < 0 else 0) * stretch
        rot[side + "Shoulder"] = axis(9 * sign * lift, "z")
        rot[side + "Arm"] = axis(
            sign * (48 * lift + 7 * other + 3 * crouch), "z"
        ) * axis(-47 * lift + 8 * other - 51 * crouch)
        rot[side + "ForeArm"] = axis(-24 * lift - 22 * other - 23 * crouch) * axis(
            -sign * (18 * lift + 15 * other + 22 * crouch), "y"
        )
        rot[side + "Hand"] = axis(sign * (-12 * lift - 8 * crouch), "z") * axis(
            -sign * (9 * lift + 8 * crouch), "y"
        )
        for i, k in enumerate(("Index", "Middle", "Ring", "Pinky")):
            for digit in (1, 2, 3):
                rot[side + "Hand" + k + str(digit)] = axis(
                    -(14 + 2.8 * i) * (other + lift * 0.54 + crouch * 0.42)
                )
    blink = sum(np.exp(-(((t - a) / 0.071) ** 2)) for a in (0.67, 2.92, 5.23))
    face = {
        "eyeBlinkLeft": blink,
        "eyeBlinkRight": blink,
        "mouthSmileLeft": 0.31 * stretch,
        "mouthSmileRight": 0.27 * stretch,
        "jawOpen": 0.17 * crouch,
    }
    return shift, rot, face
