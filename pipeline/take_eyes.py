"""Portable eye motion study. Units in mm in the subject's eye frame."""

import numpy as np
from scipy.spatial.transform import Rotation
from base import unit, ramp
from mesh import Mesh, bone_weight
from raster import read, sample
from conform import neighbor, islands


def gaze(t):
    # Saccade precedes the turn. Close camera is 0.24 radians off centre.
    lock = ramp(3.76, 3.90, t)
    turn = ramp(3.55, 4.35, t)
    camera = ramp(3.3, 5.9, t)
    yaw = lock * (0.74 - 0.98 * camera + 0.244 * (1 - turn)) + (1 - lock) * (
        -0.08 + 0.12 * ramp(1.3, 1.43, t)
    )
    yaw = np.clip(yaw, -0.31, 0.31)
    pitch = (
        -0.07 + 0.075 * lock + 0.025 * camera + 0.034 * np.sin(t * 7) * ramp(4, 5, t)
    )
    # Keep both peak samples closed at 60 Hz. Quick closure, slower release.
    blink = 0
    for at in (0.63, 2.65, 4.01, 6.31):
        blink += ramp(at - 0.094, at - 0.012, t) * ramp(at + 0.147, at + 0.013, t)
    return dict(
        eyeBlinkLeft=blink,
        eyeBlinkRight=blink,
        lookLeft=max(yaw, 0) / 0.32,
        lookRight=max(-yaw, 0) / 0.32,
        lookUp=max(pitch, 0) / 0.15,
        lookDown=max(-pitch, 0) / 0.15,
    )


def lid_adjust(skin, origin, eyes):
    # The unmodified blink travels beyond the opposing lower lid on
    # short apertures. Fit a shared contact curve on the two margin arcs.
    graph = neighbor(len(skin.v), skin.f)
    faces, _, tag = islands()
    exterior = np.zeros(len(skin.v), bool)
    exterior[faces[tag == 0]] = True
    for i, (center, r, ring) in enumerate(eyes):
        name = "eyeBlink" + ("Right", "Left")[i]
        delta = skin.shapes[name].copy() * 100
        base = skin.v * 100 - origin

        def clearance(pos, gap):
            posed = pos - center
            radius = ((posed[:, :2] / r[:2]) ** 2).sum(1)
            support = np.sqrt(np.clip(1 - radius, 0, 1)) * r[2]
            push = np.where(
                exterior & (posed[:, 2] > 1) & (radius < 0.997),
                np.maximum(0, support + gap - posed[:, 2]),
                0.0,
            )
            for _ in range(8):
                push = np.maximum(push, 0.83 * (graph @ push))
            return push

        # A globe can also poke through the lower outer corner at rest.
        push = clearance(base, 0.71)
        base[:, 2] += push
        skin.v[:, 2] += push / 100
        local = base[ring] - center
        upper = np.r_[22:28, 0:8]
        lower = np.arange(22, 6, -1)
        x = local[:, 0] * (2 * i - 1)

        def arc(idx):
            order = idx[np.argsort(x[idx])]
            return np.interp(x, x[order], local[order, 1])

        line = 0.17 * arc(upper) + 0.83 * arc(lower)
        goal = local.copy()
        goal[:, 1] = line
        goal[:, 2] = np.maximum(
            goal[:, 2],
            r[2] * np.sqrt(np.clip(1 - ((goal[:, :2] / r[:2]) ** 2).sum(1), 0, 1))
            + 0.44,
        )
        correction = np.zeros_like(delta)
        pins = goal - local - delta[ring]
        for _ in range(20):
            correction = 0.89 * (graph @ correction)
            correction[ring] = pins
        # A matching contact line alone can still leave the lid sheet
        # inside the globe. Check the surrounding exterior in the posed frame.
        correction[:, 2] += clearance(base + delta + correction, 0.88)
        skin.shapes[name] = (delta + correction) / 100


def shell(r):
    # Concentrate topology at the pupil, iris edge and limbus.
    n = 112
    angle = np.arange(n) * 2 * np.pi / n
    rho = np.r_[np.linspace(0.28, 6.7, 30), np.linspace(7.1, 12, 10)]
    xy = (
        rho[:, None, None]
        * np.stack((np.cos(angle), np.sin(angle)), 1)[None, :, :]
        / r[:2]
    )
    near = np.dstack((xy, np.sqrt(1 - (xy**2).sum(2))))
    u = np.linspace(0, 1, 25)[1:-1, None]
    theta = np.arccos(near[-1, :, 2])
    t = theta + u * (np.pi - theta)
    far = np.dstack(
        (unit(near[-1, :, :2])[None, :, :] * np.sin(t)[..., None], np.cos(t))
    )
    v = np.vstack(([0, 0, 1], near.reshape(-1, 3), far.reshape(-1, 3), [0, 0, -1]))
    a = np.arange(1, len(v) - 1)
    b = a + np.where(a % n == 0, 1 - n, 1)
    f = np.vstack(
        (
            np.c_[a[:n] * 0, a[:n], b[:n]],
            np.c_[a[:-n], a[:-n] + n, b[:-n]],
            np.c_[b[:-n], a[:-n] + n, b[:-n] + n],
            np.c_[a[-n:], a[-n:] * 0 + len(v) - 1, b[-n:]],
        )
    )
    return v, f


def globe(i, eye, pupil, tone, origin, joints):
    c, r, ring = eye
    v, f = shell(r)
    x, y, z = (v * r).T
    d = np.hypot(x, y)
    phi = np.arctan2(y, x)
    sclera = np.array([0.59, 0.55, 0.51]) * (0.41 + 0.48 * ramp(17, 5, d))[:, None]
    radial = (
        0.18 * np.sin(56 * phi + np.sin(2 * d))
        + 0.12 * np.sin(91 * phi + d)
        + 0.08 * np.sin(32 * phi - 4 * d)
    )
    iris = tone * (0.78 + radial + 0.34 * np.sin((d - 2) * 0.86))[:, None]
    iris = iris * ramp(6.2, 5.25, d)[:, None] + 0.007
    iris *= ramp(2.07, 2.38, d)[:, None]
    factor = (ramp(6.35, 5.83, d) * (z > 0))[:, None]
    colors = sclera * (1 - factor) + iris * factor
    # The observed pupil is only an approximate optical axis. Keep the
    # ellipsoid stationary by rotating its normalized parameterization.
    offset = (pupil - c[:2]) / r[:2]
    axis = Rotation.from_rotvec(
        [-offset[1], offset[0] + (0.038 if i == 0 else -0.038), 0]
    )

    def at(a, b):
        surface = Rotation.from_rotvec([-a * r[2] / r[1], b * r[2] / r[0], 0]).apply(
            axis.apply(v)
        )
        return (surface * r + c + origin) / 100

    rest = at(0, 0)
    directions = dict(
        lookLeft=(0, 0.32), lookRight=(0, -0.32), lookUp=(0.15, 0), lookDown=(-0.15, 0)
    )
    return Mesh(
        "Globe" + str(i),
        rest,
        f,
        np.zeros((len(rest), 2)),
        f,
        "Eyes",
        bone_weight(joints, len(rest)),
        {k: at(*ab) - rest for k, ab in directions.items()},
        colors=colors,
    )


def emit(doc, eyes, p, origin, joints, out, center, px):
    doc.material("Eyes", [1] * 3, 0.145)
    img = read(out / "front.png")
    for i, eye in enumerate(eyes):
        pupil = p[[468, 473][i]]
        phi = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        ring = pupil + np.stack([3.93 * np.cos(phi), 2.95 * np.sin(phi)], 1)
        color = sample(img, center + ring * [px, -px])
        tone = (np.percentile(color, 45, axis=0) / 255) ** 2.2
        doc.mesh(globe(i, eye, pupil, tone, origin, joints), morph_normals=True)
