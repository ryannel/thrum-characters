"""An inferred oral rig for closed-mouth body studies.

The generated dental arches and the CC0 tongue share a camera-independent
frame at the lip seam. No unseen teeth are treated as measurements.
"""

from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from base import triangles, ramp, unit, T, obj
from dentition import dentition
from conform import islands, mirror
from harness.articulate import wet_line
from harness.patch import subset
from harness.contact import crossings

HINGE = np.array([0.0, 24.0, -79.0])
SWING = 0.445
GLIDE = np.array([0.0, -3.0, 3.0])
FORWARD = np.array([0.0, -4.22, 5.86])
SIDE = np.array([4.53, -3.22, 0.42])


def local_frame(v, q):
    top, bottom = wet_line(len(v), q)
    z = 0.5 * (v[top[len(top) // 2]] + v[bottom[len(bottom) // 2]])
    a = v[top[-1]] - v[top[0]]
    span = np.linalg.norm(a)
    up = unit(v[133] - v[747])
    x = unit(a)
    # Use the paired eyes to carry the transverse axis through a slight smile.
    from conform import LID

    x = unit(0.4 * x + 0.6 * unit((v[LID] - v[mirror()[LID]]).mean(0)))
    d = unit(np.cross(x, up))
    basis = np.stack([x, np.cross(d, x), d])
    # The upper bridge leans in front of the chin. Account for the offset
    # between this line and the biting plane without using the reference camera.
    basis = Rotation.from_rotvec([-0.09, 0.0, 0.0]).as_matrix().T @ basis
    scale = 0.001 * np.clip(span / 0.052, 0.95, 1.055)
    return z, basis, scale


def lower_motion(p, amount, slide=0, protrude=0):
    R = Rotation.from_rotvec([SWING * amount, 0.0, 0.0]).as_matrix()
    glide = (
        GLIDE * amount
        + SIDE * abs(slide) * [np.sign(slide), 1.0, 1.0]
        + protrude * FORWARD
    )
    return (p - HINGE) @ R.T + HINGE + glide


def arches(folder, depth=12.4, wear=0.31, lod=0, root=0.42, enable=True):
    cfg = dict(archWidth=1.0, seed=77, recess=depth)
    if enable:
        cfg["relief"] = dict(prior={})
    fit = SimpleNamespace(
        identity={},
        cfg=dict(age=wear, dentition=cfg),
        d=folder,
        dental_origin=np.zeros(3),
    )
    if (folder / "mouth-study.png").exists():
        raise ValueError("A prior must not borrow a different oral study")
    items = dentition(fit, ["Head"], None, lod)
    parts = {}
    for m in items:
        ix, t = np.unique(triangles(m.f), return_inverse=True)
        p = m.v[ix] * 100.0
        low = np.linalg.norm(m.shapes["jawOpen"][ix], axis=1) > 1.0e-7
        if m.name == "Gingiva":
            # Shorten the invisible skirt while retaining the scallop.
            use = low & (p[:, 1] < -8.0)
            p[use, 1] = -8.0 + (p[use, 1] + 8.0) * root
        parts[m.name] = dict(p=p, q=t.reshape(-1, 3), uv=m.uv[ix], low=low)
    return fit, parts


def blade(
    native, width=0.702, level=1.0, backset=28.0, depth=0.57, *, sides=1.0, midline=1.0
):
    """Rounded tongue following the inner arch, with a central dorsal groove."""
    if not (0 <= sides <= 1 and 0 <= midline <= 1):
        raise ValueError("Check tongue relief fractions")
    p = native.copy() * 1000
    p[:, 0] -= 0.5 * (p[:, 0].min() + p[:, 0].max())
    p[:, 2] -= p[:, 2].max() + backset
    x, y, z = p.T
    x *= width + 0.07 * ramp(-53, -76, z)
    y[:] = (y - np.percentile(y, 98)) * depth + level
    groove = np.exp(-(((x + 0.48 * np.sin(z * 0.12)) / 2.9) ** 2)) * ramp(-24, -37, z)
    ridge = np.exp(-(((abs(x) - 6.4) / 6.7) ** 2)) * np.exp(-(((z + 31) / 15.0) ** 2))
    y += 1.51 * sides * ridge - 1.83 * midline * groove - 0.76 * ramp(9, 17, abs(x))
    # Blend the tip into the wider root over a smooth contact envelope.
    thick = abs(x)
    limit = 11.2 + 3.33 * ramp(-33, -56, z)
    x -= (
        np.sign(x)
        * 0.5
        * (thick - limit + np.hypot(thick - limit, 1.3))
        * ramp(-80, -57, z)
    )
    # Compress the hidden base to stay in the rear oral chamber.
    z[:] = np.maximum(z, -56.0) + np.minimum(z + 56.0, 0.0) * 0.65
    q = triangles(obj(T / "tongue/tongue01" / "tongue01.obj")[2])
    if q.max() >= len(p):
        raise ValueError("Wrong oral topology")
    return dict(p=p, q=q)


def tongue_keys(p):
    x, y, z = p.T
    drive = ramp(-85, -43, z)[:, None]
    carry = lower_motion(p, 1.0) - p
    motion = carry * np.array([1.0, 0.50, 0.74]) * drive
    amount = ramp(-71, -33, z)
    spread = ramp(-55, -26, z)
    tip = ramp(-40, -22, z)
    target = amount * (-6.0 - y * 0.85 - motion[:, 1] * 0.62) - 1.9 * tip
    out = np.c_[-0.3 * x * amount, target, 43.5 * spread]
    return dict(
        jawOpen=motion,
        jawForward=FORWARD * drive,
        jawLeft=SIDE * drive,
        jawRight=SIDE * [-1.0, 1.0, 1.0] * drive,
        tongueOut=out,
    )


def pose(parts, keys, amount=0.0, slide=0.0, protrude=0.0, tongue=0.0):
    out = {}
    for name, piece in parts.items():
        p = piece["p"].copy()
        if name == "Tongue":
            p += (
                keys["jawOpen"] * amount
                + keys["tongueOut"] * tongue
                + protrude * keys["jawForward"]
            )
            p += keys["jawLeft" if slide > 0 else "jawRight"] * abs(slide)
        else:
            use = piece["low"]
            p[use] = lower_motion(p[use], amount, slide, protrude)
        out[name] = (p, piece["q"])
    return out


def collision_map(meshes, detail=False):
    """Separate cross-part collisions from expected crown insertion into the gums."""
    pieces = []
    cells = []
    tags = []
    start = 0
    names = list(meshes)
    for k, (p, t) in meshes.items():
        pieces.append(p)
        cells.append(t + start)
        tags.append(np.full(len(t), names.index(k)))
        start += len(p)
    p, t, classes = np.vstack(pieces), np.vstack(cells), np.concatenate(tags)
    m = crossings(p * 0.001, t)
    if not len(m):
        return {}
    pairs = np.sort(classes[m], axis=1)
    stats = {}
    for a, b in np.unique(pairs, axis=0):
        i, j = names[a], names[b]
        if {i, j} == {"Teeth", "Gingiva"}:
            continue
        use = np.all(pairs == [a, b], axis=1)
        key = i + "+" + j
        if detail:
            pos = p[t[m[use]]].mean(axis=(1, 2))
            stats[key] = (
                int(use.sum()),
                np.percentile(pos, [0, 100], axis=0).round(1).ravel().tolist(),
            )
        else:
            stats[key] = int(use.sum())
    return stats


def review(v, q, shapes, frame, parts, keys, poses, detail=False):
    origin, basis, scale = frame
    base, _, tag = islands()
    if not np.array_equal(q, base):
        raise ValueError("Check body topology")
    idx, f = subset(q, np.isin(np.arange(len(v)), np.unique(q[tag == 1])), dilate=7)
    t = triangles(f)
    results = {}
    for values in poses:
        amount, slide, forward, tongue = values
        skin = (
            v[idx]
            + amount * shapes["jawOpen"][idx]
            + abs(slide) * shapes["jawLeft" if slide > 0 else "jawRight"][idx]
        )
        skin += forward * shapes["jawForward"][idx] + tongue * shapes["tongueOut"][idx]
        meshes = pose(parts, keys, *values)
        meshes["wall"] = ((skin - origin) @ basis.T / scale, t)
        results[str(values)] = collision_map(meshes, detail)
    return results
