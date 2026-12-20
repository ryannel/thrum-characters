"""Trace image support through the stored head, including the inferred base.

The fit works on skin. Preserve the attachment, coordinates at stationary
vertices and order of all triangles in the final, closed mesh. Check two
quantizations independently (GLB, then the native inspector). Fail closed
if a changed contour cannot be reconciled in the number of solves allowed.
"""
import numpy as np
from preserve_hits import render, witnesses, taper
from projected_bounds import spread


def stored(first, q):
    """Match from_viewer, neutral_export.write/read and inspect_pair.render."""
    v = np.float32(first.unproject(q))
    glb = np.float32(np.float32(v * .001) * 1000.)
    return glb, first.unproject(np.float32(first.project(glb)))


def encoded(first, q, original, proposed):
    """Do not introduce a new quantization on a vertex with zero displacement."""
    if (q.dtype != np.float32 or q.shape != original.shape or q.shape != proposed.shape
            or q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(proposed).all()):
        raise ValueError("Invalid projected point array")
    result = np.float32(first.project(proposed))
    fixed = np.all(original == proposed, axis=1)
    result[fixed] = q[fixed]
    return result


def conflicts(before, after, mask, count):
    ids, report = witnesses(before, after, mask)
    lost = (before >= 0) & (before < count) & (after >= count) & mask
    reverse = (after >= 0) & (after < count) & (before >= count) & mask
    report.update(obscured=int(lost.sum()), uncovered=int(reverse.sum()))
    return np.unique(np.r_[ids, before[lost], after[lost]]), report


def constrain(first, q, t, count, proposed, images, span, *, passes=4, width=.075):
    """Maintain the order and cap of the closed input. Never crop reference data."""
    if (not images or len({e.name for e in images}) != len(images)
            or passes < 1 or span <= 0 or width <= 0 or not 0 < count <= len(t)):
        raise ValueError("Invalid camera set or boundary constraints")
    original = np.float32(first.unproject(q))
    if not np.array_equal(proposed[t[count:]], original[t[count:]]):
        raise ValueError("Changed attachment")
    old = stored(first, q)
    out = proposed
    fixed = np.zeros(len(q), bool)
    history = []
    for k in range(passes + 1):
        packed = encoded(first, q, original, out)
        export = first.unproject(packed)
        if not np.array_equal(np.float32(first.project(export)), packed):
            raise ValueError("Unstable front projection")
        new = stored(first, packed)
        hold = np.zeros(len(q), bool)
        results = {}
        for path, a, b in zip(("glb", "inspector"), old, new, strict=True):
            table = {}
            for e in images:
                ids, table[e.name] = conflicts(
                    render(a, t, e), render(b, t, e), e.domain, count
                )
                hold[t[ids]] = True
            results[path] = table
        fresh = int((hold & ~fixed).sum())
        history.append(dict(fixed=int(fixed.sum()), new=fresh, paths=results))
        if not hold.any():
            return export, dict(iterations=history, remaining=0)
        if not fresh or k == passes:
            raise ValueError(f"Unresolved coverage conflict at {int(hold.sum())} vertices")
        fixed |= hold
        # Apply once relative to the proposal, even on a second or later pass.
        w = taper(spread(original, t, (~fixed).astype(float), width * span, 0.))
        out = original + (proposed - original) * w[:, None]
        out[fixed] = original[fixed]
    raise AssertionError("Missing completion")


def close_locked(s, parent, v, t, images, log, **options):
    from locked import unpack
    from swept import contacts
    from depth.shell.base_disk import detach
    from depth.shell.safety import storage_clearance
    from depth.shell.turns import bends
    from assessment import require

    q, faces, _ = unpack(parent)
    faces = np.int32(faces)
    disk = parent["baseDisk"]
    first = images[0].camera
    original = np.float32(first.unproject(q))
    skin, source = detach(original, faces, disk)
    require(skin.shape == v.shape and np.array_equal(source, t), "Changed skin topology")
    proposal = original.copy()
    proposal[:len(v)] = v
    x, audit = constrain(
        first, q, faces, len(t), proposal, images, s.fixture.span, **options
    )
    for name, points in (("encoded", x), ("viewer", np.float32(x)),
                         ("glb", stored(first, np.float32(first.project(x)))[0])):
        require(not (bends(points, faces) < 0.).any(), f"Folded {name} surface")
        require(not contacts([points], faces, [[0, 0]], margin=storage_clearance(points))[0].any(),
                f"Insufficient clearance before {name} storage")
    log.append(dict(step="coverage", measurement=audit))
    log.append(dict(step="base", disk=disk, unchanged=True))
    return x, faces, log

