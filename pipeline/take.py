"""An offline blocking take. Y up, metres, +Z travel. All rotations relative to bind."""

import numpy as np
from scipy.spatial.transform import Rotation
from base import unit, ramp

SIDES = ("Left", "Right")
FPS = 60
END = 7
START = 1.8
STEP = 0.61


def between(a, b):
    a, b = unit(a), unit(b)
    return Rotation.from_quat(unit(np.r_[np.cross(a, b), 1 + a @ b]))


def axis(deg, axis="x"):
    return Rotation.from_euler(axis, deg, degrees=True)


def foot(t, i, stride):
    # Three alternating steps, then bring the trailing foot alongside.
    lift = z = 0.0
    for k in range(i, 4, 2):
        u = np.clip((t - START - k * STEP) / STEP, 0.0, 1.0)
        z += (1 if k in (0, 3) else 2) * stride * ramp(0, 1, u)
        lift += stride * 0.16 * np.sin(np.pi * u) ** 2
    return np.array([0, lift, z])


def solve(j, t, locked=True):
    """Solve both legs in world space with a shared pelvis reach constraint."""
    rise = ramp(0.36, 1.64, t)
    lean = ramp(0.02, 0.64, t) * (1 - ramp(0.7, 1.58, t))
    phase = np.clip((t - START) / STEP, 0.0, 4.0)
    beat = np.sin(np.pi * phase)
    forward = (phase - 0.16 * np.sin(phase * np.pi / 2)) * 0.75
    walk = ramp(0, 0.7, phase) * ramp(4, 3.3, phase)
    length = sum(
        np.linalg.norm(j[a] - j[b])
        for a, b in [("LeftLeg", "LeftFoot"), ("LeftUpLeg", "LeftLeg")]
    )
    stride = 0.49 * length
    delta = np.array(
        [
            -0.045 * beat,
            (-0.49 * (1 - rise) - 0.013 - 0.016 * beat**2) * length,
            (-0.47 * (1 - rise) + 0.13 * lean) * length + stride * forward,
        ]
    )
    targets = []
    for i, side in enumerate(SIDES):
        hip, knee, ankle = [j[side + k] for k in ("UpLeg", "Leg", "Foot")]
        end = ankle + foot(t, i, stride)
        a, b = np.linalg.norm(knee - hip), np.linalg.norm(ankle - knee)
        dx, _, dz = end - hip - delta
        max_y = end[1] + np.sqrt((a + b - 0.001) ** 2 - dx**2 - dz**2) - hip[1]
        if locked:
            delta[1] = min(delta[1], max_y)
        targets.append((side, hip, knee, ankle, end, a, b))
    rot = {}
    pitch = 28 * lean + 6 * (1 - rise) + 3 * walk + 1.1 * np.sin(t * 3)
    twist = 5 * walk * np.cos(np.pi * phase)
    rot["Spine"] = axis(pitch * 0.56) * axis(twist, "y")
    rot["Spine1"] = axis(pitch * 0.44)
    rot["Neck"] = axis(-pitch * 0.55)
    glance = 1 - ramp(3.55, 4.35, t)
    rot["Head"] = axis(
        -pitch * 0.34 + 5 * glance + 2 * np.sin(t * 7) * ramp(4, 5, t)
    ) * axis(-14 * glance - twist, "y")
    for side, hip, knee, ankle, end, a, b in targets:
        sign = 1 if side == "Left" else -1
        d = end - hip - delta
        n = unit(d)
        reach = min(np.linalg.norm(d), a + b - 0.001)
        pole = np.array([sign * 0.11, 0.0, 1.0])
        along = (a * a - b * b + reach * reach) / (2 * reach)
        upper = n * along + unit(pole - n * (pole @ n)) * np.sqrt(
            max(0, a * a - along * along)
        )
        thigh = between(knee - hip, upper)
        shin = between(ankle - knee, reach * n - upper)
        rot[side + "UpLeg"] = thigh
        rot[side + "Leg"] = thigh.inv() * shin
        rot[side + "Foot"] = shin.inv()
        arm, elbow, hand = [j[side + k] for k in ("Arm", "ForeArm", "Hand")]
        swing = -sign * 19 * np.cos(np.pi * phase) * walk
        world = axis(-swing + 8 + 13 * lean) * between(
            elbow - arm, np.array([sign * (0.23 + 0.23 * (1 - rise)), -1.0, 0.0])
        )
        fore = axis(-swing - 13 - 55 * (1 - rise)) * between(
            hand - elbow, np.array([sign * 0.025, -1.0, 0.0])
        )
        rot[side + "Arm"] = (rot["Spine"] * rot["Spine1"]).inv() * world
        rot[side + "ForeArm"] = world.inv() * fore
        for finger in ("Index", "Middle", "Ring", "Pinky"):
            for k in (1, 2, 3):
                key = f"{side}Hand{finger}{k}"
                if key in j:
                    rot[key] = axis(-sign * 12, "z")
    return j["Hips"] + delta, rot


def face(t):
    blink = sum(np.exp(-(((t - at) / 0.063) ** 2)) for at in (0.63, 2.65, 4.01, 6.31))
    smile = 0.55 * ramp(4.3, 5.75, t) * ramp(6.88, 5.95, t)

    def pulses(*times):
        return sum(np.exp(-(((t - at) / 0.095) ** 2)) for at in times)

    controls = {
        "jawOpen": 0.32 * pulses(4.56, 4.92, 5.27, 5.72),
        "mouthFunnel": 0.43 * pulses(4.53, 5.26),
    }
    for side in SIDES:
        controls.update(
            {
                "eyeBlink" + side: blink,
                "mouthSmile" + side: smile,
                "cheekSquint" + side: 0.42 * smile,
                "browOuterUp" + side: 0.21 * pulses(4.52),
            }
        )
    return controls


def animate(doc, gaze=None):
    j = {k: (v[0] - doc.ground) * doc.scale for k, v in doc.joints.items()}
    times = np.arange(END * FPS + 1) / FPS
    g = doc.g
    g["animations"] = []
    clock = doc.acc(times, True)
    channels = [face(t) | (gaze(t) if gaze else {}) for t in times]
    for locked in (True, False):
        clip = dict(
            name="Approach" if locked else "ReachControl", channels=[], samplers=[]
        )

        def add(node, path, x):
            clip["channels"].append(
                dict(sampler=len(clip["samplers"]), target=dict(node=node, path=path))
            )
            clip["samplers"].append(
                dict(
                    input=clock,
                    output=doc.acc(np.asarray(x, "f")),
                    interpolation="LINEAR",
                )
            )

        poses = [solve(j, t, locked) for t in times]
        add(doc.bones["Hips"], "translation", [p for p, r in poses])
        for k in poses[0][1]:
            add(doc.bones[k], "rotation", [r[k].as_quat() for p, r in poses])
        for i, node in enumerate(g["nodes"]):
            if "mesh" in node:
                keys = g["meshes"][node["mesh"]].get("extras", {}).get("targetNames")
                if keys:
                    add(
                        i,
                        "weights",
                        np.array([[row[k] for k in keys] for row in channels]).ravel(),
                    )
        g["animations"].append(clip)


def seated_contact(doc, cloth):
    """Skin the suit using the runtime's four weights, including jacket tails."""
    j = {k: (x[0] - doc.ground) * doc.scale for k, x in doc.joints.items()}
    hip, local = solve(j, 0.0)
    world = {}

    def transform(k):
        if k not in world:
            parent = doc.joints[k][2]
            if not parent:
                world[k] = (hip, Rotation.identity())
            else:
                point, r = transform(parent)
                world[k] = (
                    point + r.apply(j[k] - j[parent]),
                    r * local.get(k, Rotation.identity()),
                )
        return world[k]

    v = (cloth.v - doc.ground) * doc.scale
    idx = np.argsort(-cloth.w, axis=1)[:, :4]
    w = np.maximum(np.take_along_axis(cloth.w, idx, axis=1), 0)
    w /= w.sum(1, keepdims=True)
    posed = np.zeros_like(v)
    for i, k in enumerate(j):
        a, b = np.nonzero(idx == i)
        if len(a):
            p, r = transform(k)
            posed[a] += (p + r.apply(v[a] - j[k])) * w[a, b, None]
    z = hip[2] - 0.03
    m = (abs(posed[:, 2] - z) < 0.23) & (abs(posed[:, 0]) < 0.265)
    return [0.0, float(posed[m, 1].min()), float(z)]
