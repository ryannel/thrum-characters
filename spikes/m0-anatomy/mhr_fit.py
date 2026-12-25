"""Fit the MHR head PCA to the same two known-geometry targets at both LODs."""

from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from mhr_assets import source, convert
from trial import target

# Material sites shared by the two pinned triangle meshes. The inner lip and
# canthal points are estimated rim sites, not observations of hidden anatomy.
SITES = dict(
    glabella=2786,
    nasion=2778,
    pronasale=2767,
    subnasale=2758,
    labiale_superius=2751,
    labiale_inferius=2736,
    pogonion=2830,
    menton=2838,
    left_exocanthion=1548,
    right_exocanthion=4434,
    left_endocanthion=1329,
    right_endocanthion=4215,
    left_chelion=2131,
    right_chelion=5017,
    left_tragion=322,
    right_tragion=3208,
    vertex_crown=2810,
)
# MHR's gaze pivot sits posterior to the socket inferred from the physical
# 24 mm replacement globe, so reference the lid rims rather than the joint.
ORIGIN = np.array([0.0, -109.31, 1623.32])


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def plate(v, anchors, length=30.0):
    return np.exp(-cdist(v, anchors, "sqeuclidean") / (2 * length**2))


@lru_cache(maxsize=2)
def fit_parameters(actor):
    """Bounded PCA and anisotropic scale, then a smooth landmark residual.

    Fit once on LOD1 so LOD0 gains no independent shape optimization. Outer
    head coverage is approximated by a trimmed point-to-plane step; exclude
    shoulder cuts, teeth, wet margins and eye sockets from that step.
    """
    goal = target(actor)
    points, t, marks = goal["vertices"], goal["triangles"], goal["landmarks"]
    s = source(1)
    v = convert(s["base_shape"]) - ORIGIN
    pca = convert(s["shape_vectors"][20:40]).transpose(1, 2, 0)
    design = np.concatenate((pca, 0.095 * v[:, :, None] * np.eye(3)), axis=2)
    ix = np.array(list(SITES.values()))
    dest = np.array([marks[k] for k in SITES])
    # Include the posterior and lateral envelope so PCA also changes cheek,
    # cranial width and jaw angle. No access to expression or texture targets.
    a, b, c = points[t].transpose(1, 0, 2)
    n = np.zeros_like(points)
    np.add.at(n, t, np.cross(b - a, c - a)[:, None])
    n /= np.maximum(1e-8, np.linalg.norm(n, axis=1, keepdims=True))
    tree = cKDTree(points)
    x, y, z = v.T
    valid = np.flatnonzero((z > -116) & ((y > 8) | (z > 16) | (abs(x) > 46) | (z < -90)))
    coef = np.zeros(23)
    for it in range(10):
        A = [design[ix].reshape(-1, 23), np.diag([7.0] * 20 + [1.8] * 3)]
        b = [(dest - v[ix]).ravel(), np.zeros(23)]
        if it:
            predicted = v[valid] + design[valid] @ coef
            d, j = tree.query(predicted)
            scale = (0.29 / np.sqrt(1 + (d / 10) ** 2))[:, None]
            plane = n[j] * scale
            A.append(np.einsum("ni,nij->nj", plane, design[valid]))
            b.append(np.einsum("ni,ni->n", plane, points[j] - v[valid]))
        coef = np.clip(np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)[0], -2.15, 2.15)
    fitted = v + design @ coef
    anchors = np.vstack((v[ix], (v[2744] + v[2743]) * 0.5))
    delta = np.vstack((dest - fitted[ix], marks["stomion"] - (fitted[2744] + fitted[2743]) * 0.5))
    # Smooth corrections preserve native lip thickness and ear cartilage.
    # A finite ridge prevents overfitting non-homologous points of the two cages.
    reg = np.full(len(anchors), 0.067)
    reg[[2, 6, 7, -1]] = 0.018
    field = np.linalg.solve(plate(anchors, anchors) + np.diag(reg), delta)
    return coef, anchors, field


def fit(actor, lod, ids):
    c, anchors, field = fit_parameters(actor)
    src = source(lod)
    x = convert(src["base_shape"][ids]) - ORIGIN
    modes = convert(src["shape_vectors"][20:40, ids])
    fitted = x * (1 + 0.095 * c[-3:]) + np.einsum("kij,k->ij", modes, c[:-3]) + plate(x, anchors) @ field
    eyes = {}
    for key, sign in [("left", 1), ("right", -1)]:
        centre = np.asarray(target(actor)["landmarks"][key + "_eye"])
        eyes["Eye" + key.title()] = centre
        relative = x - [32.08 * sign, 0, 0]
        d = np.linalg.norm(relative, axis=1)
        relative[:, 1] -= 1.48 * smooth((19.0 - abs(relative[:, 0])) / 11.0)
        # Keep the contact band calibrated to the same globe for both heads.
        w = smooth((29 - d) / 13)[:, None]
        fitted += (relative + centre - fitted) * w
    # Fit the auricular silhouette independently of the tragion. The same
    # skull width can accompany substantially different ear flares.
    head = target(actor)["vertices"]
    for sign in (-1, 1):
        donor = (
            smooth((x[:, 0] * sign - 69.0) / 16) * smooth((x[:, 1] - 52) / 25) * smooth((x[:, 2] + 64) / 16)
        )
        ref = head[(head[:, 1] > 55) & (head[:, 2] > -50) & (head[:, 2] < 25), 0] * sign
        top = np.percentile(ref, 99.9)
        fitted[:, 0] += sign * donor * (top - np.max(fitted[donor > 0.97, 0] * sign))
    return fitted, eyes
