"""Motion measurements in material coordinates, independent of the image fit.

Position arrays are millimetres, y up, anterior +z, subject left +x. Group
membership uses the *neutral* skeleton, never a new region cut in each pose.
The named surface patches do not imply observed muscle activation.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.spatial import ConvexHull, QhullError

SIDES = ("Left", "Right")
ROOTS = ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head")
CHAINS = ("Shoulder", "Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot", "ToeBase")
REQUIRED = ROOTS + tuple(side + key for side in SIDES for key in CHAINS)


def length(a):
    return np.linalg.norm(a, axis=-1)


def along(points, line):
    """Signed coordinate in bone lengths and distance to the finite segment."""
    a, b = line
    axis = b - a
    if axis @ axis < 1e-8:
        raise ValueError("Degenerate bone")
    t = ((points - a) * axis).sum(-1) / (axis @ axis)
    return t, length(points - a - np.clip(t, 0.0, 1.0)[..., None] * axis)


def labels(points, joints):
    """Split an upright, forward facing neutral A stance into bilateral patches."""
    p = np.asarray(points)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite rest coordinates")
    for k in REQUIRED:
        b = np.asarray(joints[k])
        if b.shape != (2, 3) or not np.isfinite(b).all() or length(b[1] - b[0]) < 1.0:
            raise ValueError("Missing or short " + k)
    crown = joints["Head"][1, 1]
    scale = (crown - 0.5 * sum(joints[s + "ToeBase"][1, 1] for s in SIDES)) / 1700.0
    if not 0.40 < scale < 1.6 or joints["LeftArm"][0, 0] < joints["RightArm"][0, 0]:
        raise ValueError(
            "Expected an upright A stance in mm with positive x on subject left"
        )
    x, y, z = p.T
    result = np.empty(len(p), dtype="U32")
    for side in SIDES:
        sign = 1 if side == "Left" else -1
        jid = lambda k: joints[side + k]
        shoulder, elbow, wrist = (jid(k)[0] for k in ("Arm", "ForeArm", "Hand"))
        hip, knee, ankle = (jid(k)[0] for k in ("UpLeg", "Leg", "Foot"))
        tag = np.full(len(p), "abdomen", dtype="U25")
        chest = joints["Spine1"][0]
        waist = joints["Spine"][0]
        neck = joints["Neck"][0]
        head = joints["Head"][0]
        mid = joints["Hips"][0]
        front = z >= waist[2]
        ax = sign * x
        collar = abs(shoulder[0])
        tag[~front] = "lumbar"
        tag[y < waist[1]] = np.where(front[y < waist[1]], "pelvis", "seat")
        tag[(ax > 0.77 * abs(hip[0])) & (y < mid[1] + 35 * scale)] = "hip"
        tag[(y >= chest[1]) & front] = "chest"
        tag[(y >= chest[1]) & ~front] = "back"
        tag[(y > chest[1] + 60 * scale) & ~front & (ax > 24 * scale)] = "scapula"
        tag[(y > shoulder[1]) & front] = "clavicle"
        tag[(y > shoulder[1]) & ~front & (ax < 0.6 * collar)] = "trapezius"
        tag[(y > neck[1] - 45 * scale) & (ax < 0.46 * collar)] = "neck"
        tag[y > head[1] - 22 * scale] = "head"
        tag[
            (y > head[1] - 32 * scale)
            & (z > head[2] + 28 * scale)
            & (y < head[1] + 55 * scale)
        ] = "chin"
        u, fore = along(p, jid("ForeArm"))
        v, upper = along(p, jid("Arm"))
        # Geometric support rather than weights, so inspecting an arm remains
        # possible if a wrong thigh weight is precisely the regression.
        arm = (
            (ax > collar * 0.72) & (upper < 85 * scale) & (y < shoulder[1] + 63 * scale)
        )
        arm |= (
            (ax > collar * 1.14)
            & (y < neck[1])
            & ((fore < 80 * scale) | (ax > abs(wrist[0]) * 0.77))
        )
        high = arm & (upper <= fore)
        tag[high] = np.where(z[high] >= shoulder[2], "biceps", "triceps")
        tag[high & (v < 0.35)] = "deltoid"
        tag[arm & ~high] = "forearm"
        tag[arm & (length(p - elbow) < 65 * scale)] = np.where(
            z[arm & (length(p - elbow) < 65 * scale)] >= elbow[2],
            "elbow_inner",
            "elbow_outer",
        )
        tag[arm & (u > 0.90)] = "wrist"
        tag[arm & (u > 1.08)] = "hand"
        tag[arm & (u > 1.33)] = "digits"
        tag[high & (ax < collar) & (y < shoulder[1] - 18 * scale)] = "axilla"
        leg = (y < hip[1] - 66 * scale) & ~arm
        tag[leg] = np.where(z[leg] > hip[2], "thigh", "hamstring")
        lower = leg & (y < knee[1])
        tag[lower] = np.where(z[lower] > knee[2], "shin", "calf")
        band = leg & (np.abs(y - knee[1]) < 70 * scale)
        tag[band] = np.where(z[band] >= knee[2], "knee_front", "knee_back")
        tag[lower & (y < ankle[1] + 59 * scale)] = "ankle"
        feet = lower & (
            (y < ankle[1] - 21 * scale)
            | ((y < ankle[1] + 16 * scale) & (z > ankle[2] + 45 * scale))
        )
        tag[feet] = "foot"
        tag[feet & (z < ankle[2] + 12 * scale)] = "heel"
        tag[feet & (z > jid("ToeBase")[0, 2])] = "toes"
        use = x >= 0 if sign == 1 else x < 0
        result[use] = np.char.add(side.lower() + "_", tag[use])
    return result


def joint_angle(u, v):
    """Angle between directed lines. Straight continuation measures zero."""
    scale = length(u) * length(v)
    if scale < 1e-8:
        raise ValueError("Need two distinct segments")
    return float(np.degrees(np.arccos(np.clip(u @ v / scale, -1.0, 1.0))))


def axes(j):
    """Absolute bone axes and adjacent rotations together expose substitutions."""
    u = {k: b[1] - b[0] for k, b in j.items()}
    y = np.array([0.0, 1.0, 0.0])
    out = {k.lower(): joint_angle(u[k], y) for k in ROOTS}
    for s in SIDES:
        for name, a, b in (
            ("elbow", "Arm", "ForeArm"),
            ("knee", "UpLeg", "Leg"),
            ("ankle", "Leg", "Foot"),
            ("wrist", "ForeArm", "Hand"),
        ):
            out[s.lower() + "_" + name] = joint_angle(u[s + a], u[s + b])
        out[s.lower() + "_arm_lift"] = joint_angle(u[s + "Arm"], -u["Spine2"])
        out[s.lower() + "_hip"] = joint_angle(u[s + "UpLeg"], -u["Hips"])
        out[s.lower() + "_collar"] = joint_angle(u[s + "Shoulder"], u["Spine2"])
    return out


def percentile(x, weights, quantile):
    if not 0 <= quantile <= 1 or len(x) == 0:
        raise ValueError("Check area sample")
    i = np.argsort(x)
    w = weights[i]
    if (
        w.sum() <= 0
        or (w < 0).any()
        or not np.isfinite(w).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Check values and area")
    at = np.searchsorted(np.cumsum(w, dtype=float), quantile * w.sum(dtype=float))
    return float(x[i[min(at, len(i) - 1)]])


def area(v, t):
    a, b, c = np.asarray(v, dtype=float)[t].transpose(1, 0, 2)
    return 0.5 * length(np.cross(b - a, c - a))


def support(vertices, soles, centroid):
    """Distance inside the convex hull of sole contacts, signed in millimetres."""
    points = vertices[soles][:, [0, 2]]
    if len(points) < 3:
        return None
    try:
        planes = ConvexHull(points).equations
    except QhullError:
        return None
    return -float(np.max(planes[:, :2] @ np.asarray(centroid)[[0, 2]] + planes[:, 2]))


def center(v, t, origin):
    """Constant-density signed volume centroid. Require a closed oriented skin."""
    a, b, c = (v[t] - origin).astype(float).transpose(1, 0, 2)
    mass = np.einsum("ij,ij->i", a, np.cross(b, c))
    if abs(mass.sum()) < 1.0e-6:
        raise ValueError("No body volume")
    return (mass @ (a + b + c)) / (4 * mass.sum()) + origin, float(mass.sum() / 6.0e6)


def sealed(t):
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 0)
    n = int(t.max()) + 1
    key = np.sort(e, axis=1).astype(np.int64) @ np.array([n, 1])
    i = np.argsort(key)
    return bool(
        len(i) % 2 == 0
        and np.array_equal(e[i[::2]], e[i[1::2], ::-1])
        and (len(i) < 4 or (key[i[2::2]] != key[i[1:-1:2]]).all())
    )
