"""Small bounded updates to an arbitrary triangle surface using visible-ray moments."""

from dataclasses import replace
import numpy as np
from scipy import sparse
from depth.fusion import Settings, moments
from depth.rays import face_geometry
from .surface import Surface


def register_ranges(seed, views):
    """Estimate translation only from overlapping first hits on the frozen seed."""
    shifted, offsets = [], {}
    for view in views:
        hit, _, z = view.render(seed.xyz, seed.faces)
        ok = view.valid & (hit >= 0)
        if not ok.any():
            raise ValueError("No calibration rays in " + view.name)
        bias = float(np.median(z[ok] - view.z[ok]))
        offsets[view.name] = bias
        shifted.append(replace(view, z=view.z + np.float32(bias)))
    return shifted, offsets


def guarded_step(mesh, normals, axis, delta):
    """Keep triangle orientation on this step, including at GLB precision.

    Damping only the vertices of each offending face can move the fold one
    triangle down a strip at every attempt. If that still happens after ten
    checks, backtrack the whole remaining move towards the known safe mesh.
    """
    t = mesh.faces

    def oriented(xyz):
        p, q, r = xyz[t].transpose(1, 0, 2)
        return np.einsum("ij,ij->i", np.cross(q - p, r - p), normals) > 0

    delta = delta.copy()
    for attempt in range(27):
        proposal = mesh.xyz + axis * delta[:, None]
        bad = ~oriented(proposal)
        if not bad.any():
            bad = ~oriented(proposal.astype("f").astype(float))
        if not bad.any():
            return proposal, delta, attempt
        if attempt < 10:
            delta[t[bad]] *= 0.35
        else:
            delta *= 0.5
    raise ValueError("No orientation-preserving step at export precision")


def refine(
    seed, views, step, iterations=4, depth=True, slopes=2.0, width=4.0, frozen=()
):
    """Approximate the plane solve by a diagonal step plus damped graph diffusion.

    Every iteration re-renders visibility. Suppress unsupported translations
    and cap motion near small edges. This cannot replace missing components.
    """
    t = seed.faces
    mesh = Surface(seed.xyz.copy(), t, seed.prior)
    a = mesh.adjacency()
    avg = sparse.diags(1 / np.asarray(a.sum(1)).ravel()) @ a
    settings = Settings(
        use_depth=depth, slopes=slopes * step, width=width * step, incidence=1.0
    )
    moves = []
    for _ in range(iterations):
        n, _ = face_geometry(mesh.xyz, t)
        axis = mesh.axes()
        gradient = np.zeros(t.shape)
        diagonal = np.zeros(t.shape)
        for o in views:
            h, g, _ = moments(mesh.xyz, t, n, o, settings)
            gradient += g
            diagonal += np.diagonal(h, axis1=1, axis2=2)
        cosine = np.einsum("ijk,ik->ij", axis[t], n).clip(0, 1)
        rhs = np.bincount(t.ravel(), (gradient * cosine).ravel())
        mass = np.bincount(t.ravel(), (diagonal * cosine**2).ravel())
        d = rhs / (mass + 0.04 * step**2)
        d = 0.5 * d + 0.5 * (avg @ d)
        delta = np.clip(0.55 * d, -0.5 * step, 0.5 * step)
        delta[np.isin(mesh.prior, frozen)] = 0.0
        mesh.xyz, delta, attempt = guarded_step(mesh, n, axis, delta)
        moves.append(
            dict(
                rms=float(np.mean(delta**2) ** 0.5),
                max=float(abs(delta).max()),
                backtracks=attempt,
            )
        )
    return mesh, dict(moves=moves)


def support(mesh, views, tolerance):
    """Count fit cameras with agreeing visible hits on incident triangles."""
    n, _ = face_geometry(mesh.xyz, mesh.faces)
    count = np.zeros(len(mesh.xyz), dtype="f")
    for o in views:
        hit, _, z = o.render(mesh.xyz, mesh.faces)
        ok = o.valid & (hit >= 0) & (abs(z - o.z) <= tolerance)
        ids = np.unique(hit[ok])
        ids = ids[n[ids] @ o.camera.R[2] > 0.15]
        count[np.unique(mesh.faces[ids])] += 1
    return count
