"""Close opposing wet surfaces on the actual subdivision stencils.

Use both the nearest separation and the straight path through the cut.
Project the result back to a safe neighbourhood of the rolled rest pose.
"""

import numpy as np
from scipy import sparse
from lip_rings import BOOTH
from conform import islands
from harness.contour_fit import cuts
from harness.sliding_contact import Projection, DrivenBounds
from harness.lid_motion import Planes
from inspection.contacts import classify
from inspection.tissue_gap import margins, sections, closest, channel, stencil, point


def patches(s):
    band = np.zeros((s.op.shape[1], 2))
    band[:, 0] = 12
    q, _, isl = islands()
    band[np.unique(q[isl == 1]), 0] = -1.0
    for patch in BOOTH:
        band[patch, 0] = np.arange(len(patch))[:, None]
        band[patch, 1] = np.arange(patch.shape[1]) - 12
    return margins(s.t[s.r == 0], s.op @ band)


def controls(s):
    if s.level != 0:
        raise ValueError("Measure commissures on cage")
    # Use material coordinates at each pose. Count an unchanged blink
    # only once. The wider suite still tests the actual blink.
    ids = np.asarray(BOOTH)[:, 2, 12]
    rows = np.searchsorted(s.ix, ids)
    if not np.array_equal(s.ix[rows], ids):
        raise ValueError("Check corner IDs")
    want = {"stock/rest", "pose/sad/1", "pose/seal/1"}
    result = {}
    for i, (name, _) in enumerate(s.states):
        if name in want:
            x = np.sort(s.samples[i, rows, 0].astype(float))
            if x[1] - x[0] < 10.0:
                raise ValueError("Check commissure span")
            result[i] = x.mean() + np.linspace(-0.42, 0.42, 45) * (x[1] - x[0])
    if len(result) != len(want):
        raise ValueError("Missing sealed samples")
    return result


def constraints(extra, faces, xs, p, A, u, margin, overlap):
    pieces = []
    positions = []
    obs = []
    pitches = np.arange(-90.0, 91.0, 1.0)
    for x in xs:
        a, b = [sections(p, t, x) for t in faces]
        if a is None or b is None:
            raise ValueError("Missing tissue at section")
        dist, ia, ib = closest(a, b)
        if dist < 0.0001:
            raise ValueError("Ambiguous opposing tissue")
        pts = point(a, ia) - point(b, ib)
        pieces.append(stencil(a, ia) - stencil(b, ib))
        positions.append([0.0, *(pts / dist)])
        obs.append((dist, 0.12, 2.0))
        # The local envelope of the projected channel is piecewise linear
        # at fixed section witnesses. Recompute the witnesses each pass.
        g = channel(a, b, pitches)
        k = g.argmax()
        z = np.deg2rad(pitches[k])
        R = np.array([np.cos(z), -np.sin(z)])
        if g[k] > -0.10:
            pieces.append(
                a.bary[(a.sites @ R).argmin()] - b.bary[(b.sites @ R).argmax()]
            )
            positions.append([0.0, *R])
            obs.append((g[k], -0.135, 4.0))
    J = extra.matrix(sparse.vstack(pieces, format="csr") @ A, np.asarray(positions))
    cur, goal, w = np.asarray(obs).T
    weights = sparse.diags(w)
    extra.record(weights @ J, w * (goal - cur + J @ u.ravel()), 1.0)
    cond = goal > 0
    bounds = DrivenBounds(
        J[cond], J[cond] @ u.ravel() - cur[cond] + np.minimum(margin, cur[cond] * 0.7)
    )
    if overlap and (~cond).any():
        # Keep the new lip witness pair overlapping in that direction
        # through future passes, even if a different ray then limits the cut.
        c = ~cond
        plane = DrivenBounds(-J[c], cur[c] + overlap - J[c] @ u.ravel())
        bounds = DrivenBounds.stack([bounds, plane])
    return bounds, float(np.median(cur[cond]))


def contact(
    stacks, p0, skin, d, release, *, anchors=(), rounds=3, margin=0.02, overlap=0.0
):
    band = np.asarray(BOOTH)
    mobile = np.zeros(len(p0), bool)
    mobile[band[:, :6]] = True
    mass = np.ones(len(p0))
    mass[band[:, 4:]] = 5
    mass[band[:, 0]] = 2
    u = np.zeros_like(d)
    states = []
    planes = []
    stations = controls(stacks[0])
    if [s.level for s in stacks[:2]] != [0, 1]:
        raise ValueError("Fit contact on cage and first subdivision")
    for s in stacks[:2]:
        A = s.op[:, mobile]
        faces = patches(s)
        offset = s.op @ d
        for i, x in stations.items():
            p = s.samples[i].astype(float)
            p[: len(offset)] += offset
            if len(classify(s.r, s.tree.pairs(p))[0]):
                raise ValueError("Initial pose not clear")
            states.append((s, i, p, A, faces, x))
    # Other expressions and isolated controls can load the same closed margin.
    # Preserve these as constraints without treating them as observations.
    frozen = [
        (s, i)
        for s in stacks[:2]
        for i, (name, row) in enumerate(s.states)
        if i not in stations and release.weights(row)[0] == 1.0
    ]
    guards = {}
    # A separation plane made before the lips roll can have almost
    # the opposite normal. Use the closest verified intermediate arc.
    reference = {}
    notes = []
    for j in range(rounds):
        extra = Planes(mobile.sum())
        info = {}
        for s, i, v, A, f, x in states:
            p = v[: A.shape[0]] + A @ u[mobile]
            bounds, dist = constraints(extra, f, x, p, A, u[mobile], margin, overlap)
            info[f"{s.level}/{s.states[i][0]}"] = dist
            planes.append(bounds)
        extra.seal()
        for attempt in range(10):
            fit = Projection(
                (p0 + d)[None],
                skin,
                mobile,
                DrivenBounds.stack(planes),
                mass,
                limit=0.36,
                smooth=7.0,
                penalty=(6.0, 36.0),
                extra=(extra.A, extra.rhs),
            )
            result, r = fit.solve(
                np.zeros_like(u[None]), iterations=180, initial=u[None]
            )
            val = result[0]
            failed = 0
            for s, i, v, A, _, _ in states:
                q = v.copy()
                q[: A.shape[0]] += A @ val[mobile]
                bad = classify(s.r, s.tree.pairs(q))[0]
                if len(bad):
                    cut = cuts(v, s.t, bad, A, margin=margin)
                    planes.append(DrivenBounds(cut.rows, cut.floor))
                    failed += len(bad)
            if not failed and j >= rounds - (2 if overlap else 1):
                for s in stacks[:2]:
                    A = s.op[:, mobile]
                    offset = s.op @ (d + val)
                    for frame, i in frozen:
                        if frame is not s:
                            continue
                        q = s.samples[i].astype(float)
                        q[: A.shape[0]] += offset
                        bad = classify(s.r, s.tree.pairs(q))[0]
                        if len(bad):
                            name = f"{s.level}/{s.states[i][0]}"
                            guards[name] = len(bad)
                            if name not in reference:
                                reference[name] = None
                                for idx, anchor in enumerate(anchors):
                                    v = s.samples[i].astype(float)
                                    v[: A.shape[0]] += s.op @ anchor
                                    if not len(classify(s.r, s.tree.pairs(v))[0]):
                                        reference[name] = idx
                                        break
                            idx = reference[name]
                            a = anchors[idx] if idx is not None else np.zeros_like(d)
                            v = s.samples[i].astype(float)
                            v[: A.shape[0]] += s.op @ a
                            cut = cuts(v, s.t, bad, A, margin=margin)
                            planes.append(
                                DrivenBounds(
                                    cut.rows,
                                    cut.floor + cut.rows @ (a - d)[mobile].ravel(),
                                )
                            )
                            failed += len(bad)
                if failed:
                    print("guarding", guards, flush=True)
            if not failed:
                break
        else:
            raise ValueError("Unable to place both surfaces")
        print("pressure", j, attempt, info, r, flush=True)
        notes.append(
            dict(
                before=info,
                attempts=attempt + 1,
                projection=r,
                guards=guards.copy(),
                reference=reference.copy(),
            )
        )
        u = val
    return d + u, notes
