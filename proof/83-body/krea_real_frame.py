"""An adult rest frame and a fixed gaze target for each of the ten cameras.

Uses the same checked CC0 target displacements as the local harness. No
latent or sample from these trials can enter an approved sculpt.
"""

from functools import lru_cache
import cv2
import numpy as np
from h3_pose_study import source, scene, joints, raster
from h3_rig import base, deform
from harness import space
from krea_fit_depth import fixed, RING, VIEWS
from krea_real_pose import ramp, split
from krea_real_pod import INPUT
from krea_fit import node, exact

ADULTS = {
    "c": (
        22,
        {
            "Mass": 0.38,
            "Muscle": 0.26,
            "Shoulder span": -0.24,
            "Neck girth": -0.12,
            "Rib cage": -0.26,
            "Chest": 0.19,
            "Chest projection": 0.90,
            "Waist": -0.47,
            "Seat": 0.47,
            "Thigh": 0.42,
            "Calf": 0.20,
            "Femur length": 0.16,
            "Shin length": 0.12,
            "Upper arm": 0.1,
            "Pelvis width": 0.22,
        },
    ),
    "b": (
        36,
        {
            "Mass": 0.08,
            "Muscle": 0.56,
            "Chest projection": 0.12,
            "Waist": 0.24,
            "Shoulder span": 0.12,
            "Pelvis width": -0.16,
            "Thigh": 0.23,
            "Head length": 0.12,
            "Calf": 0.23,
            "Upper arm": 0.15,
            "Chest": 0.04,
        },
    ),
}


def adapt(anchors, open_hands=False):
    """Same limb rotations, translated to rotate about the selected adult's joints."""
    old = (
        joints("open", 0, 0, 55, 12)
        if open_hands
        else joints("relaxed", -18, -40, 10, 2)
    )
    result = {k: (np.eye(3), np.zeros(3)) for k in anchors}
    for side in ("Left", "Right"):
        parent, offset = np.eye(3), np.zeros(3)
        for label, pivot in (
            ("Arm", "Arm"),
            ("Elbow", "ForeArm"),
            ("ForeArm", "ForeArm"),
            ("Hand", "Hand"),
        ):
            key = side + label
            p = anchors[side + pivot][0]
            m = old[key][0]
            t = parent @ p + offset - m @ p
            result[key] = (m, t)
            parent, offset = m, t
        for key in anchors:
            if key.startswith(side + "Hand") and key[-1] in "123":
                p = anchors[key[:-1] + "1"][0]
                m = old[key][0]
                result[key] = (m, parent @ p + offset - m @ p)
    return result


@lru_cache(maxsize=10)
def form(who):
    opened = who.startswith("open")
    who = who.removeprefix("open")
    if who == "m":
        return knit()
    variant = "c" if who in ("d", "e") else who
    years, coeff = ADULTS[variant]
    neutral, modes = space.adult("female", years)
    shape = neutral + sum(amount * modes[k][1] for k, amount in coeff.items())
    if variant == "c":
        fuller = space.delta(
            "breast/female-young-averagemuscle-averageweight-maxcup-maxfirmness"
        )
        differences = fuller - modes["Chest projection"][1]
        shape += 0.49 * differences
        shape += 0.16 * space.delta("breast/breast-point-decr")
        shape += 0.16 * space.delta("hip/hip-scale-depth-incr")
    v = shape * 10
    j, weights = base.skeleton(v)
    xyz = deform(v[: space.BODY], j, weights[: space.BODY], adapt(j, opened))
    # Align to decimetres and centre the adult between the same camera bounds.
    height = np.ptp(xyz[:, 1])
    q = xyz * (16.6589 / height)
    q[:, 1] += -8.1676 - q[:, 1].min()
    x, y, z = q.copy().T
    # Hold the heel centres about a foot apart with the same toe direction.
    q[:, 0] -= np.sign(x) * 0.62 * ramp(-y, 0.1, 7.2)
    arm = np.array([any(t in k for t in ("Arm", "Hand", "Elbow")) for k in j])
    limb = np.clip(
        weights[: space.BODY, arm].sum(1) / weights[: space.BODY].sum(1), 0, 1
    )
    trunk = 1 - limb
    # Slight shoulder drop applied from the clavicle through the whole chain.
    q[:, 1] -= 0.13 * (limb + trunk * ramp(np.abs(x), 0.60, 1.90) * ramp(y, 3.8, 5.6))
    if variant == "c":
        rear = ramp(-z, -0.24, 0.90)
        seat = np.exp(-(((y - 0.06) / 1.14) ** 2))
        q[:, 2] -= trunk * rear * 0.21 * seat
        # The alternatives vary only chest volume. Keep the abdomen, pelvis and arms fixed.
        if who in ("d", "e"):
            weight = (
                ramp(z, 0.62, 1.75)
                * trunk
                * ramp(y, 2.52, 3.21)
                * ramp(-y, -5.20, -4.03)
            )
            strength = {"d": 0.24, "e": 0.40}[who]
            q[:, 2] += weight * strength
            q[:, 0] += x * weight * strength * 0.19
    return q


def knit():
    # Laplacian smoothing on the torso of the 3D guide only, like a soft jersey
    # bridging short ridges. Keep the rig, head and fingers unchanged.
    from scipy.sparse import coo_matrix

    q = 0.52 * form("c") + 0.48 * form("d")
    x, y, z = q.copy().T
    sector = (
        ramp(y, -2.0, -0.75) * ramp(-y, -5.24, -4.65) * ramp(-np.abs(x), -1.91, -1.47)
    )
    rear = ramp(-z, -0.08, 0.72)
    q[:, 2] += (
        sector
        * rear
        * (
            0.15 * np.exp(-(((y - 0.13) / 0.84) ** 2))
            - 0.08 * np.exp(-(((y + 0.73) / 1.44) ** 2))
        )
    )
    q[:, 2] += (
        ramp(z, 0.58, 1.58) * 0.095 * np.exp(-(((y - 4.39) / 0.56) ** 2)) * sector
    )
    q[:, 0] += (
        x * 0.035 * sector * ramp(z, 0.75, 1.39) * np.exp(-(((y - 3.66) / 0.72) ** 2))
    )
    tri = source()[1]
    ix = tri.reshape(-1)
    jx = np.roll(tri, 1, axis=1).reshape(-1)
    adjacency = coo_matrix((np.ones(len(ix)), (ix, jx)), shape=(len(q), len(q))).tocsr()
    adjacency += adjacency.T
    adjacency.data[:] = 1.0
    degree = np.maximum(adjacency.sum(axis=1).A, 1)
    amount = sector[:, None] * 0.51
    for _ in range(5):
        q += amount * (adjacency @ q / degree - q)
    return q


def project(who, view, width=768, head=0):
    if view not in RING or width % 32 or not 0 <= head <= 25:
        raise ValueError("Check camera")
    xyz = form(who)
    yaw, tilt = VIEWS[view]
    camera = (yaw, -45 if tilt < 0 else tilt)
    if abs(yaw) == 45 and head:
        # Diagnostic only. Do not mix with an unrotated rig in a claimed turn.
        x, y, z = xyz.T
        xyz = xyz.copy()
        a = np.deg2rad(-head * np.sign(yaw)) * ramp(y, 5.55, 6.35)
        xyz[:, 0] = np.cos(a) * x + np.sin(a) * (z - 0.37)
        xyz[:, 2] = -np.sin(a) * x + np.cos(a) * (z - 0.37) + 0.37
    cam, q, w, h = scene(xyz, camera, width)
    center = np.array([w / 2, h / 2])
    z = q[:, 2]
    pivot = (z.max() + z.min()) / 2
    uv = (q[:, :2] - center) / (1.0 - (q[:, 2:3] - pivot) / 48.0)
    stretch = np.min(center * 1.76 / np.ptp(uv, axis=0))
    offset = (uv.min(0) + uv.max(0)) / 2
    q[:, :2] = center + stretch * (uv - offset)
    return q, w, h


@lru_cache(maxsize=120)
def surface(who, view, width=768, head=0):
    q, w, h = project(who, view, width, head)
    idx, _, depth = raster(q, source()[1], w, h)
    visible = idx >= 0
    z = depth[visible]
    out = np.zeros((h, w), np.uint8)
    out[visible] = np.rint(105 + 150 * (z - z.min()) / np.ptp(z))
    ok, b = cv2.imencode(".png", out)
    if not ok:
        raise ValueError("Guide")
    return b.tobytes()


def photo(
    who,
    view,
    write,
    *,
    head=0,
    width=768,
    stop=8,
    seed=707,
    cfg=1.0,
    strength=1.0,
    words=1,
):
    g = fixed(view, other=who.removeprefix("open") == "b")
    token = f"studyqfit{who}{view}_{head}_{width}.png"
    exact(INPUT / token, surface(who, view, width, head), write)
    g["guide"]["inputs"]["image"] = token
    g["latent"]["inputs"].update(width=width, height=width * 3 // 2)
    g["depth"]["inputs"]["strength"] = strength
    yaw, tilt = VIEWS[view]
    side = "right" if yaw < 0 else "left"
    direction = abs(yaw)
    sentence = g["positive"]["inputs"]["text"]
    if words and direction == 45 and not tilt:
        if words == 1:
            t = f"Her navel and the front of her tank are visible. She is staring intently to the {side}, nose pointing {side}, both pupils directed far to the {side} at a mark on the wall across the room at her eye height. Her face is viewed obliquely in three-quarter profile."
        elif words == 2:
            t = f"She is looking out of frame to the {side}. The tip of her nose almost touches the outline of her far cheek. Her eyes are focused on the horizon to the {side}."
        else:
            t = f"The {side}-facing woman looks straight along her sternum, her gaze follows the direction of her toes. The bridge of her nose partly conceals her far eye."
        sentence = sentence.replace("She wears", t + " She wears")
    if words and tilt < 0:
        sentence = sentence.replace(
            "She wears",
            f"She looks high above us towards the distant horizon to the {side}. She wears",
        )
    if words and (tilt < 0 or (direction == 45 and not tilt)):
        s = sentence.index("fingers open.") + len("fingers open.")
        sentence = sentence[:s] + " " + sentence[sentence.index("Even ambient") :]
    if words and who.removeprefix("open") != "b":
        sentence = sentence.replace(
            "fair freckled Irish skin.",
            "fair freckled Northern Irish skin, a very full bust on a narrow ribcage, small waist, round hips, strong long legs.",
        )
    if words:
        sentence = sentence.replace(
            "athletic crop tank", "cotton jersey cropped tank with a round neckline"
        )
        sentence = sentence.replace(
            "Even ambient illumination from the entire sphere including below, shadowless cross polarized studio photography.",
            "Uniform diffuse light filling every shadow. Unretouched photograph of a real person in a studio.",
        )
    g["positive"]["inputs"]["text"] = sentence
    if cfg > 1:
        avoid = (
            "making eye contact, looking at us, looking at camera, looking down, "
            if view != "front"
            else ""
        )
        g["negative"] = node(
            "CLIPTextEncode",
            clip=["clip", 0],
            text=avoid
            + "square shoulders, stiff, plastic, mannequin, duplicate, 3D render",
        )
    g["sampler"]["inputs"].update(cfg=cfg, seed=seed)
    return split(g, stop) if stop < 8 else g


def trials(tag, write):
    def make(who, view="rightquarter", **kw):
        return photo(who, view, write, **kw)

    if tag == "softfit":
        return {
            "ga": make("m"),
            "gb": make("m", "right"),
            "gc": make("m", stop=5),
            "gd": make("m", cfg=1.38),
            "ge": make("m", "quarter"),
        }
    if tag == "frames":
        return {
            "fa": make("d"),
            "fb": make("d", "right"),
            "fc": make("c"),
            "fd": make("d", words=2),
            "fe": make("d", "front"),
            "ff": make("d", words=3),
            "fg": make("b"),
            "fh": make("d", "lowright"),
        }
    raise ValueError(tag)
