"""Fit one pair of articulated hands. Camera-specific landmark jitter cannot edit the grip."""

from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from scipy import sparse
from base import unit
from harness.open_pose import FINGERS
from harness.pose import SIDES
from harness.orbit import rotate
from harness.surface import adjacency, surface_spacing, linear
from harness.patch import around


def skeleton(bones, side):
    base = side + "Hand"
    points = [bones[base][0]]
    for finger in FINGERS:
        k = base + finger
        points.extend(bones[k + str(i)][0] for i in [1, 2, 3])
        points.append(bones[k + "3"][1])
    return np.array(points)


def restore(bones, side, points):
    base = side + "Hand"
    bones[side + "ForeArm"][1] = points[0]
    bones[base][0] = points[0]
    bones[base][1] += (points[1::4][1:] - skeleton(bones, side)[1::4][1:]).mean(0)
    for i, finger in enumerate(FINGERS):
        for j in (1, 2, 3):
            bones[base + finger + str(j)] = points[4 * i + j : 4 * i + j + 2].copy()


@dataclass
class Observation:
    side: str
    view: object
    cam: np.ndarray
    pixels: np.ndarray
    votes: int


PARENT = np.array([0, 1, 2, 3] * 5) + np.repeat(np.arange(5) * 4, 4)
PARENT[::4] = 0


def fit_hands(rest, observations, steps=10):
    """Solve a shared 3D phalanx graph and a local palm transform per camera.

    A fingertip landmark represents the pad centre, not the end of the bone.
    Derivatives of all residuals are computed in one batch for each iteration.
    """
    sides = np.array([SIDES.index(ob.side) for ob in observations])
    cameras = np.stack([ob.cam for ob in observations])
    R = rotate(cameras)
    h2 = [0, observations[0].view.height / 2, 0]
    target = np.stack([ob.view.metric(ob.pixels[:, :2]) for ob in observations])
    pivots = rest[sides, 0] - h2
    centres = (R @ pivots[:, :, None])[:, :, 0]
    tip = [4, 8, 12, 16, 20]
    vote = np.array([ob.votes for ob in observations])
    frontal = np.abs(R[:, 2, 2])
    stability = frontal**3
    fix = np.where(R[:, 2, 2] > 0.93, 0.20, 1.0)
    # Depth, differences of neighbouring segments and the mirrored pair are regularised.
    rest_d = rest[:, 1:] - rest[:, PARENT]
    lengths = np.linalg.norm(rest_d, axis=2)
    tol = 0.0031 + 0.002 * (1 - frontal) ** 2
    site = np.ones(21)
    site[0] = 0.42
    site[1:4] = 0.64
    site[1::4] *= 0.75
    weight = (0.17 + 0.83 * frontal) / tol * np.minimum(1, vote / 2)
    jitter = np.array([0.008, 0.008, 0.14, 0.21, 0.115, 0.036])[None, :] * fix[:, None]
    jitter[:, :2] *= 1.8 - 0.8 * stability[:, None]
    s = np.ones((2, 21, 3)) * 0.014
    s[:, 0] = [0.005, 0.005, 0.006]
    s[:, 1::4] = 0.007
    s[:, :, 2] *= 0.84
    prior = np.r_[s.ravel(), jitter.ravel()]

    def decode(x):
        return rest + x[:, :126].reshape(-1, 2, 21, 3), x[:, 126:].reshape(
            -1, len(sides), 6
        )

    def residual(x):
        a, b = decode(x * prior)
        dist = a - rest
        u = a[:, :, 1:] - a[:, :, PARENT]
        stretch = np.linalg.norm(u, axis=3) - lengths
        sp = dist[:, :, 1:].reshape(-1, 2, 5, 4, 3)
        fd = np.diff(sp, axis=3)
        cd = np.diff(fd, axis=3)
        symmetry = dist[:, 0] - dist[:, 1] * [-1, 1, 1]
        q = (
            Rotation.from_rotvec(b[:, :, 2:5].reshape(-1, 3))
            .as_matrix()
            .reshape(len(b), -1, 3, 3)
        )
        p = a[:, sides].copy()
        p[:, :, tip] -= unit(p[:, :, tip] - p[:, :, np.array(tip) - 1]) * 0.0055
        local = (p - rest[sides, None, 0]) @ R.transpose(0, 2, 1)
        pos = local @ q.transpose(0, 1, 3, 2) + centres[:, None, :]
        scale = np.exp(b[:, :, 5:6])
        xy = (
            pos[:, :, :, :2]
            * cameras[:, None, 2:3]
            / (1.0 - cameras[:, None, 6:7] * pos[:, :, :, 2:3])
        )
        origin = (
            centres[:, :2] * cameras[:, 2:3] / (1.0 - cameras[:, 6:] * centres[:, 2:])
        )
        xy = (
            xy * scale[:, :, None, :]
            + ((1 - scale) * origin + b[:, :, :2] + cameras[:, :2])[:, :, None, :]
        )
        errors = (xy - target) * weight[:, None, None] * site[:, None]
        errors = errors / np.sqrt(1 + (errors[:1] / 3.6) ** 2)
        return np.concatenate(
            [
                t.reshape(len(x), -1)
                for t in (
                    errors,
                    x,
                    symmetry / 0.0036,
                    stretch / (0.0009 + lengths * 0.045),
                    fd / 0.004,
                    cd / 0.0024,
                )
            ],
            axis=1,
        )

    x = np.zeros(len(prior))
    history = []
    for _ in range(steps):
        y = residual(np.vstack((x, x + np.eye(len(x)) * 1.0e-4)))
        r = y[0]
        J = (y[1:] - r) * 1.0e4
        step = np.linalg.solve(J @ J.T + 0.005 * np.eye(len(x)), J @ r)
        history.append(round(float(np.linalg.norm(r)), 4))
        x -= step * 0.84
        if np.max(abs(step)) < 1.0e-4:
            break
    a, b = decode(x[None] * prior)
    poses = [
        around(c, z[:] + h2, k, h2[1] * 2) for c, z, k in zip(cameras, pivots, b[0])
    ]
    return a[0], poses, history


def transport(v, q, skin, names, rest, fit):
    """Carry each digit by its segment, with a coupled integration across the palm."""
    movements = np.zeros_like(v)
    support = np.zeros(len(v))
    for side, old, new in zip(SIDES, rest, fit):
        d = new - old
        for k, bone in enumerate(names):
            if not bone.startswith(side + "Hand"):
                continue
            w = skin[:, k]
            ids = np.flatnonzero(w)
            if not len(ids):
                continue
            pts = v[ids]
            if bone == side + "Hand":
                # Approximate the field on the metacarpals by inverse distance smoothing.
                anchors = np.r_[0, 1, 5, 9, 13, 17]
                gap = np.linalg.norm(pts[:, None] - old[anchors], axis=2)
                b = 1.0 / (0.017**2 + gap**2) ** 1.55
                delta = (b @ d[anchors]) / b.sum(1, keepdims=True)
            else:
                j = (
                    1
                    + FINGERS.index(bone[len(side + "Hand") : -1]) * 4
                    + int(bone[-1])
                    - 1
                )
                base = old[j]
                u = old[j + 1] - base
                a = np.clip(((pts - base) @ u) / (u @ u), -0.3, 1.3)
                # Swing the radius along with each phalanx without adding roll.
                r = unit(u)
                t = unit(new[j + 1] - new[j])
                omega = np.cross(r, t)
                ang = np.arctan2(np.linalg.norm(omega), r @ t)
                Q = Rotation.from_rotvec(unit(omega) * ang).as_matrix()
                delta = (
                    d[j]
                    + a[:, None] * (d[j + 1] - d[j])
                    + (pts - base - a[:, None] * u) @ (Q - np.eye(3)).T
                )
            movements[ids] += w[ids, None] * delta
            support[ids] += w[ids]
    a, b, D = adjacency(q, len(v))
    L = D.T @ D
    h2 = surface_spacing(D, v)
    pin = h2 / 0.004**2 + 6 * (1.0 - support) ** 2
    # Screen out spurious corners at the metacarpophalangeal joints.
    result = linear(
        sparse.diags(pin) + 0.38 * L + 0.18 * L.T @ L, pin[:, None] * movements
    )
    return result, support


def preserve_caps(ref, moved, points):
    """Apply a rigid change at each nail and blend through the distal joint."""
    out = moved.copy()
    tips = points[4::4]
    distal = points[3::4]
    for base, tip in zip(distal, tips):
        radius = np.clip(np.linalg.norm(tip - base) * 0.68, 0.016, 0.021)
        distance = np.linalg.norm(ref - tip, axis=1)
        w = np.exp(-0.5 * (distance / (0.55 * radius)) ** 2)
        w = w / w.sum()
        p = w @ ref
        q = w @ moved
        A = (ref - p).T @ (w[:, None] * (moved - q))
        U, _, V = np.linalg.svd(A)
        U[:, -1] *= np.linalg.det(U @ V)
        target = (ref - p) @ (U @ V) + q
        r = np.clip((distance / radius - 0.72) / 0.70, 0, 1)
        out += (1.0 - r * r * (3.0 - 2 * r))[:, None] * (target - moved)
    return out


def hand_frame(points):
    down = unit(points[9] - points[0])
    across = unit(points[5] - points[17])
    palm = unit(np.cross(down, across))
    # Open palms in the camera-facing rest convention.
    if palm[2] < 0:
        palm = -palm
    return down, across, palm


def form(v, normal, points, mode="planar"):
    """Regional volume hints for exposed tendons, knuckles and palmar pads.

    A restrained local prior at a supported joint is safer than integrating the
    outline through an occluded web. The returned vector field is in metres.
    """
    from base import ramp

    down, across, palm = hand_frame(points)
    k = 1000 * 0.093 / np.linalg.norm(points[9] - points[0])
    p = (v - points[0]) * k
    j = (points - points[0]) * k
    weight = normal @ palm
    back = ramp(0.12, -0.7, weight)
    inside = ramp(-0.10, 0.7, weight)
    dorsal = np.zeros(len(v))
    pad = np.zeros(len(v))
    joint = np.zeros(len(v))

    def gauss(x):
        return np.exp(-0.5 * x * x)

    for i, base in enumerate((5, 9, 13, 17)):
        s = j[base]
        u = unit(s)
        a = p @ u
        b = p @ unit(np.cross(u, palm))
        lng = np.linalg.norm(s)
        mix = ramp(12, 48, a) * ramp(lng + 4, lng - 25, a)
        # Each metacarpal follows its own line of pull toward the carpus.
        tendon = b + (i - 1.6) * 6 * ramp(lng, 18, a)
        dorsal += (0.48 * gauss(tendon / 2.5) - 0.12 * gauss(tendon / 6.5)) * mix
        for t in (0, 1, 2):
            c = j[base + t]
            d = unit(j[base + t + 1] - j[base + max(0, t - 1)])
            longitudinal = (p - c) @ d
            x = (p - c) @ unit(np.cross(d, palm))
            other = gauss(x / [6.8, 5.1, 4.2][t])
            knob = gauss((longitudinal + [1.0, 0.3, 1.0][t]) / [6.2, 4.4, 3.8][t])
            lateral = ramp(11, 7, abs(x))
            dorsal += [1.20, 0.69, 0.48][t] * other * knob
            side = gauss(x / [9.2, 7.2, 5.9][t])
            joint += [0.23, 0.41, 0.26][t] * knob * side * lateral
            # The crease itself is observed separately. Restore the neighbouring fat pad.
            pad += (
                (
                    [0.77, 0.32, 0.24][t]
                    * gauss((longitudinal - [0.4, 9.0, 8.0][t]) / [7.8, 6.0, 5.0][t])
                    - [0.17, 0.22, 0.12][t]
                    * gauss((longitudinal - [9.0, 0.0, 0.0][t]) / [2.4, 1.98, 1.6][t])
                )
                * other
                * lateral
            )
    if mode == "raw":
        return (
            normal
            * (
                (back * dorsal + inside * pad + joint * (1 - 0.64 * np.abs(weight))) / k
            )[:, None]
        )
    separation = np.min(np.linalg.norm(p[:, None] - j[[5, 9, 13, 17]], axis=2), axis=1)
    return (
        palm * (inside * pad - 0.8 * back * dorsal)[:, None]
        + normal
        * (joint * ramp(15, 26, separation) * (1.0 - 0.7 * np.abs(weight)))[:, None]
    ) / k
