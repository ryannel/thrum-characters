"""Adapt exposed lid and lip bands on a connected performance cage."""

from types import SimpleNamespace
import numpy as np
from scipy import sparse
from base import triangles, ramp, subset
from conform import LID, mirror, islands, neighbor
from lip_rings import BOOTH
from lip_seal import margins
from harness.optics import eye_position
from harness.surface import adjacency, surface_spacing, linear, damp_foldovers
from harness.contact import crossings


def wet_line(index, q):
    return margins(np.arange(index), q, True)


def ordered(points, run, x):
    order = np.argsort(points[run, 0])
    idx = run[order]
    return np.column_stack(
        [np.interp(x, points[idx, 0], points[idx, k]) for k in (1, 2)]
    )


def soften(v, q, idx, values, distance, stiff=0.1, weight=4.0):
    a, b, D = adjacency(q, len(v))
    h = surface_spacing(D, v)
    metric = np.clip(
        0.5
        * (np.sqrt(h[a]) + np.sqrt(h[b]))
        / np.maximum(np.linalg.norm(D @ v, axis=1), 0.0001),
        0.55,
        3.0,
    )
    L = D.T @ sparse.diags(metric) @ D
    amount = np.zeros(len(v))
    amount[idx] = weight
    pin = np.zeros_like(v)
    pin[idx] = values
    return linear(
        L + stiff * L.T @ L + sparse.diags(h / distance**2 + amount),
        pin * amount[:, None],
    )


def seal_line(v, q, strength=1.0, gap=0.00009):
    """Make both wet margins approach a shared 3D arch while retaining distinct skin walls."""
    top, bottom = wet_line(len(v), q)
    mask = np.unique(np.r_[top, bottom])
    span = np.ptp(v[top, 0])
    centre = 0.5 * (v[top[0], 0] + v[top[-1], 0])
    wanted = np.zeros_like(v)
    for sign, run in ((1, top), (-1, bottom)):
        x = v[run, 0]
        y, z = (0.5 * (ordered(v, top, x) + ordered(v, bottom, x))).T
        u = abs(x - centre) / span
        softness = ramp(0.474, 0.36, u)
        wanted[run, 1] = (y + 0.5 * sign * gap - v[run, 1]) * softness
        wanted[run, 2] = (z - v[run, 2]) * softness * 0.81
    np.unique(np.asarray(BOOTH)[:, :4])
    prepared = soften(v, q, mask, wanted[mask], 0.006, 0.045, 12.0)
    prepared[mask] = wanted[mask]
    # The wetted margin faces forward. Preserve a little more height just behind it.
    for j in (0, 1, 3):
        for ring in BOOTH:
            run = ring[j]
            x = v[run, 0]
            uy = ordered(v, top, x)[:, 0]
            ly = ordered(v, bottom, x)[:, 0]
            y = 0.5 * (uy + ly)
            u = abs(x - centre) / span
            sign = np.sign(12.0 - np.arange(20))
            margin = sign * (v[run, 1] + prepared[run, 1] - y)
            prepared[run, 1] += (
                sign
                * np.maximum(0, (0.00009 if j == 1 else 0.00019) - margin)
                * ramp(0.44, 0.33, u)
            )
    _, _, D = adjacency(q, len(v))
    new, _ = damp_foldovers(v, v + prepared * strength, triangles(q), D, 0.28)
    return new


def eyelids(v, q, shapes, adjust=True):
    """Use the original closed-ring solver on the face charts of this body."""
    from palpebral import condition, chart

    f, t, tag = islands()
    if not np.array_equal(q, f):
        raise ValueError("Check body chart")
    ids, _, head, _ = subset(f, t, tag == 0)
    mesh = SimpleNamespace(
        v=v[ids] * 10, f=head, shapes={k: d[ids] * 10 for k, d in shapes.items()}
    )
    eyes = {}
    charts = {}
    for side, ring in (("Left", LID), ("Right", mirror()[LID])):
        centre, radius = eye_position(v, side)
        eyes[side] = np.stack([centre, radius])
        if adjust:
            rings = condition(mesh, ring, centre * 10, radius * 10, True)
        else:
            rings = chart(mesh, ring, centre * 10, True)
        charts[side] = ids[rings]
    v[ids] = mesh.v * 0.1
    for name in shapes:
        shapes[name][ids] = mesh.shapes[name] * 0.1
    return eyes, charts


def reserve(v, q, shapes, eyes, charts, margin):
    """Reserve clearance at the exterior of the globe from open to full closure."""
    W = neighbor(len(v), q)
    ext = np.zeros(len(v))
    _, _, tag = islands()
    ext[q[tag == 0]] = 1.0
    for side, (centre, radius) in eyes.items():
        name = "eyeBlink" + side
        blink = shapes[name]
        ring = charts[side]
        weight = ext.copy()
        weight[ring[:1]] = 0.0
        weight[ring[1]] *= 0.72

        def push(pos):
            local = pos - centre
            r2 = ((local[:, :2] / radius[:2]) ** 2).sum(1)
            surface = radius[2] * np.sqrt(np.clip(1.0 - r2, 0, 1))
            mag = (
                np.maximum(0.0, surface + margin - local[:, 2])
                * weight
                * ramp(0.0004, 0.0025, local[:, 2])
                * ramp(1.02, 0.92, r2)
            )
            for _ in range(6):
                mag = np.maximum(mag, 0.81 * (W @ mag))
            return mag

        delta = push(v)
        v[:, 2] += delta
        blink[:, 2] -= delta
        for amt in [1.0, 0.75, 0.50, 0.32, 1.0]:
            gap = push(v + amt * blink)
            blink[:, 2] += gap * np.clip(1.0 / amt, 1.0, 2.15)


def statistics(v, q, shapes, eyes, charts):
    # Evaluate a dense-enough local chart with no contribution from distant joints.
    eye = np.stack([a[0] for a in eyes.values()])
    selected = np.linalg.norm(v[:, None] - eye[None], axis=2).min(1) < 0.037
    from harness.patch import subset as region

    idx, quad = region(q, selected, 2)
    tri = triangles(quad)
    blink = shapes["eyeBlinkLeft"] + shapes["eyeBlinkRight"]
    pairs = []
    for amt in np.linspace(0, 1, 9):
        moving = v + amt * blink
        key = crossings(moving[idx], tri)
        pairs.append(len(key))
        if amt == 1.0 and len(key):
            domain = idx[tri[key[:, 0]]]
            a, b, tag = islands()
            exterior = np.zeros(len(v), bool)
            exterior[q[tag == 0]] = True
            print(
                "blink inner",
                int((~exterior[domain]).any(1).sum()),
                "of",
                len(key),
                flush=True,
            )
    print("blink cage", pairs, flush=True)
    return dict(pairs=pairs)


def commissure(v, q, shapes, sigma=0.0048, inner=0.0029, outer=0.011):
    """Transport closed lip controls by one local 3D field through both walls.

    Weight by Euclidean distance across the wet line, not distance on the skin.
    MouthClose is the counter-motion to jawOpen. Fit the pair together, then
    subtract the original jaw swing to retain its additive convention.
    """
    from scipy.spatial import cKDTree

    top, bottom = wet_line(len(v), q)
    line = np.unique(np.r_[top, bottom])
    dist = cKDTree(v[line]).query(v)[0]
    idx = np.flatnonzero(dist < outer)
    middles = np.unique(np.asarray(BOOTH)[:, :5])
    delta = v[middles, None, :] - v[idx][None]
    W = np.exp(-0.5 * ((delta / np.array([sigma, 0.0065, 0.0075])) ** 2).sum(2))
    W = (W / np.maximum(W.sum(0), 1e-12)).T
    fade = ramp(outer, inner, dist[idx, None])
    for key, move in shapes.items():
        closed = key.startswith(
            (
                "cheekPuff",
                "mouthClose",
                "mouthSmile",
                "mouthPress",
                "mouthPucker",
                "mouthLeft",
                "mouthRight",
                "mouthRoll",
                "mouthShrugLower",
            )
        )
        if not closed:
            continue
        pos = move + shapes["jawOpen"] if key == "mouthClose" else move
        # Coherent translation at the contact line avoids rolling one lip through the other.
        move[idx] += fade * (W @ pos[middles] - pos[idx])


def refine_controls(v, q, shapes, radius=0.006, steps=15):
    """Project isolated control states toward the local limit only near intersections.

    Sample intermediate states as well as both extrema. Use an expanding
    envelope around the contact so the adjacent patches move together.
    """
    from scipy.spatial import cKDTree
    from harness.patch import subset as region

    idx, quad = region(q, v[:, 1] > v[747, 1] - 0.06)
    tri = triangles(quad)
    base = v[idx]
    a = quad.ravel()
    sides = np.roll(quad, -1, axis=1).ravel()
    corners = np.roll(quad, -2, axis=1).ravel()
    n = len(base)
    deg = np.bincount(a, minlength=n)
    A = sparse.csr_matrix(
        (np.tile([4.0, 1.0], len(a)), (a.repeat(2), np.c_[sides, corners].ravel())),
        shape=(n, n),
    )
    smooth = sparse.diags(1.0 / (deg * (deg + 5))) @ (
        A + sparse.diags(deg**2, dtype=float)
    )
    changes = {}
    for key, move in shapes.items():
        start = move[idx].copy()
        rel = shapes["jawOpen"][idx] if key == "mouthClose" else 0.0
        state = start + rel
        env = np.zeros(n)
        trace = []
        for j in range(steps + 1):
            count = 0
            hot = []
            for w in (1.0, 0.75, 0.50, 0.25):
                m = crossings(base + w * state, tri)
                if len(m):
                    hot.append(np.unique(tri[m]))
                    count += len(m)
            trace.append(count)
            if not count or j == steps:
                break
            hit = np.unique(np.concatenate(hot))
            distance = cKDTree(base[hit]).query(base)[0]
            env = np.maximum(env, ramp(radius * 1.6, radius * 0.25, distance))
            goal = base + state
            state += 0.58 * env[:, None] * (smooth @ goal - goal)
        if len(trace) > 1:
            move[idx] = state - rel
            changes[key] = dict(
                pairs=trace,
                peak_mm=round(
                    float(np.linalg.norm(move[idx] - start, axis=1).max() * 1000), 4
                ),
            )
    return changes
