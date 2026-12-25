"""Fit the same ICT Light basis to either development head, in millimetres."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator


# Source material landmarks from the Multi-PIE 68 table and adjacent midline
# loops of the pinned topology. Both eyes in this solve are virtual 24 mm globes.
MARKS = {
    "vertex_crown": 10527, "glabella": 2015, "nasion": 978,
    "pronasale": 4841, "subnasale": 1147,
    "labiale_superius": 0, "labiale_inferius": 5518,
    "pogonion": 968, "menton": 966,
    "left_exocanthion": 3721, "right_exocanthion": 1507,
    "left_endocanthion": 3742, "right_endocanthion": 1528,
    "left_chelion": 6213, "right_chelion": 5708,
    "left_tragion": 7039, "right_tragion": 7766,
}
EYE_RIMS = [[3751, 3756, 3732, 3725], [1537, 1542, 1518, 1511]]
VIRTUAL = np.array([[31.5, -83.8, 35.1], [-31.5, -83.8, 35.1]])


def normals(vertices, tri):
    a, b, c = vertices[tri].transpose((1, 0, 2))
    n = np.cross(b - a, c - a)
    m = np.zeros_like(vertices)
    for j in tri.T:
        np.add.at(m, j, n)
    return m / np.linalg.norm(m, axis=1, keepdims=True).clip(min=1e-10)


def fit(data, goal):
    """Regularised point-to-plane ICP, anchored to the same material sites.

    Fit 100 identity modes and a weak scale and pitch prior. The final low
    frequency registration carries whole attached assemblies together. Keep
    dental, eyelid and lip contact out of nearest-surface fitting.
    """
    markers = goal["landmarks"]
    dst = goal["vertices"]
    normal = normals(dst, goal["triangles"])
    tree = cKDTree(dst)
    base = np.concatenate([data["neutral"][:21451], VIRTUAL])
    base -= VIRTUAL.mean(0)
    pca = data["pca"][:, :21451]
    centres = pca[:, EYE_RIMS].mean(axis=2)
    modes = np.concatenate([pca, centres], axis=1) - centres.mean(axis=1, keepdims=True)
    affine = np.eye(3)[:, None, :] * base[None] * .055
    pitch = base[:, [0, 2, 1]] * [0., -.045, .045]
    modes = np.concatenate([modes, affine, pitch[None]])
    mi = [*MARKS.values(), 5533, 5517, -2, -1]
    desired = np.array([markers[k] for k in MARKS] + [markers["stomion"]] * 2 +
                       [markers["left_eye"], markers["right_eye"]])
    weights = np.array([20, 85, 100, 150, 100, 90, 90, 110, 75, 38, 38, 40, 40,
                        55, 55, 15, 15, 35, 35, 450, 450], float)
    h = modes[:, mi].reshape(len(modes), -1)
    d = (desired - base[mi]).ravel()
    hw = h * weights.repeat(3)
    a0 = hw @ h.T + 220. * np.eye(len(modes))
    b0 = hw @ d
    ids = np.r_[0:5512, 6706:10532]
    pts = base[ids]
    ids = ids[(pts[:, 2] > -120) &
              ~((abs(pts[:, 0]) < 51) & (abs(pts[:, 2]) < 11)) &
              ~((abs(pts[:, 0]) < 28) & (abs(pts[:, 2] + 68) < 14))]
    e = base[ids]
    basis = modes[:, ids]
    coeff = np.linalg.solve(a0, b0)
    residuals = []
    for _ in range(7):
        x = e + np.einsum("i,ijk->jk", coeff, basis)
        dist, nearest = tree.query(x)
        n = normal[nearest]
        w = (1 + (dist / 6.) ** 2) ** -1
        h = np.einsum("ijk,jk->ij", basis, n)
        b = ((dst[nearest] - e) * n).sum(axis=1)
        hw = h * w
        coeff = np.linalg.solve(a0 + hw @ h.T, b0 + hw @ b)
        residuals.append(float(np.sqrt(np.mean(dist ** 2))))
    fitted = base + np.einsum("i,ijk->jk", coeff, modes)
    # One anchor for the sealing line. Separate upper and lower solves would
    # collapse the interior of the mouth as both approach the same target.
    p = np.vstack([fitted[mi[:-4]], fitted[[5533, 5517]].mean(0), fitted[-2:]])
    delta = np.delete(desired, -3, axis=0) - p
    kernel = RBFInterpolator(p, delta, kernel="gaussian", epsilon=1 / 28, smoothing=.18)
    fitted += kernel(fitted)
    fitted -= fitted[-2:].mean(0)
    err = np.linalg.norm(fitted[mi] - desired, axis=1)
    return fitted[:-2], dict(pca=coeff[:100].tolist(), affine=coeff[100:].tolist(),
                             iterations_rms_to_nearest_vertex_mm=residuals,
                             anchor_errors_mm=dict(zip(MARKS, err[:len(MARKS)].tolist())))
