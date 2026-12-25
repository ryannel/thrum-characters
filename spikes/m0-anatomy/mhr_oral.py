"""CC0 intraoral inserts for the otherwise empty MHR articulation joints."""

import numpy as np
from mhr_assets import TEETH, TONGUE, donor, islands, rig
from mhr_fit import smooth
from trial import jaw_space, pitch


def component(v, q, uv, w, keep):
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    selected = q[keep][:, tri].reshape(-1, 3)
    ix, remap = np.unique(selected, return_inverse=True)
    return (v[ix], remap.reshape(-1, 3)), w[ix], uv[keep][:, tri].reshape(-1, 3, 2)


def sleeve(geometry, weights, uv, wet, split=0.72, depth=25.6):
    """Unfold the mobile rear wall behind the molar sockets.

    The unaltered CC0 mesh joins the two arches with a band about 4 mm high.
    Introduce a single posterior crease at a constant jaw weight, interpolating
    each triangle's UVs separately across seams. No cut crosses a rigid arch.
    """
    vertices, triangles = geometry
    points, w = list(vertices), list(weights)
    cache, out, tex = {}, [], []

    def crossing(i, j):
        k = tuple(sorted((i, j)))
        f = (split - weights[i]) / (weights[j] - weights[i])
        if k not in cache:
            cache[k] = len(points)
            points.append(vertices[i] + f * (vertices[j] - vertices[i]))
            w.append(split)
        return cache[k], f

    for tri, chart in zip(triangles, uv):
        side = weights[tri] > split
        if side.all() or not side.any():
            out.append(tri)
            tex.append(chart)
            continue
        start = np.flatnonzero(side == (side.sum() == 1))[0]
        i, j, k = np.roll(tri, -start)
        u, v, t = np.roll(chart, -start, axis=0)
        a, f = crossing(i, j)
        b, g = crossing(k, i)
        p = u + f * (v - u)
        q = t + g * (u - t)
        out.extend(((i, a, b), (a, j, k), (a, k, b)))
        tex.extend(((u, p, q), (p, v, t), (p, t, q)))
    result = np.asarray(points)
    w = np.asarray(w)
    fold = np.minimum(w / split, (1 - w) / (1 - split))
    result[:, 1] += fold * depth * smooth((abs(result[:, 0] - wet[0]) - 7.5) / 6.0)
    return (result, np.array(out)), w, np.array(tex)


class Insert:
    """Rigid crowns and gingiva, a compliant posterior bridge, and skinned tongue."""

    def __init__(self, wet, width):
        self.rest, self.jaw_weights, self.uv = {}, {}, {}
        self.wet = wet
        scale = np.clip(width / 53.0, 0.96, 1.05)
        p, q, uv = donor(TEETH)
        labels = islands(q, len(p))
        if not (labels.max() == 32 and np.sum(labels == 0) == 1852):
            raise ValueError("Wrong dentition")
        # Level the donor occlusal plane before placing the two arches.
        v = (p - [0, -132, 622]) @ pitch(-np.arctan(0.235)).T
        x, y, z = v.T
        post = smooth((y - 44.5) / 6.0)
        w = np.clip((7 - z) / 14.0, 0.0, 1.0) * post + (z < 0) * (1 - post)
        w[labels != 0] = labels[labels != 0] <= 16
        # Keep the entire back transition attached. The native lower gingiva
        # extends into the throat. Compress only the deep, hidden root.
        z[:] = np.maximum(z, -12) + np.minimum(z + 12, 0) * 0.24
        v *= np.array([1.15 * scale, 1.02, 1.11])
        self.insertion = 8.3
        v += wet + [0, self.insertion, -0.55] + w[:, None] * [0, 1.7, -3.45]
        gum = labels[q[:, 0]] == 0
        hi = (w[q] == 0).all(1)
        lo = (w[q] == 1).all(1)
        for key, mask in [
            ("UpperTeeth", hi & ~gum),
            ("LowerTeeth", lo & ~gum),
            ("UpperGums", hi & gum),
            ("LowerGums", lo & gum),
            ("OralFloor", ~(hi | lo)),
        ]:
            part = component(v, q, uv, w, mask)
            if key == "OralFloor":
                part = sleeve(*part, wet)
            self.rest[key], self.jaw_weights[key], self.uv[key] = part
        # Retain the CC0 tongue's 224-quad chart under a five-joint skin.
        p, q, uv = donor(TONGUE)
        lingual = (p - [0, p[:, 1].min(), p[:, 2].max()]) * [0.62 * scale, 0.49, 0.46]
        x, y, z = lingual.T
        x *= 0.75 + 0.25 * smooth(y / 13) - 0.10 * smooth(y / 18.0)
        z += 1.35 - 0.94 * np.exp(-((x / 3) ** 2)) * smooth(y / 8)
        lingual += wet + [0, 21, 0]
        self.rest["Tongue"], self.jaw_weights["Tongue"], self.uv["Tongue"] = component(
            lingual, q, uv, np.ones(len(p)), np.ones(len(q), bool)
        )
        # Retarget native head-space segment lengths to the new seated blade.
        chain = np.array([rig()[f"c_tongue{k}"] for k in range(5)])
        station = np.r_[0, np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=1))]
        station /= station[-1]
        self.pivots = wet + np.stack(
            [np.zeros(5), 61 - 38 * station, -9 + (0.13 * (chain[:, 1] - chain[0, 1]))], axis=1
        )
        progression = np.clip((61 - (lingual[:, 1] - wet[1])) / 38, 0, 1)
        self.skin = np.exp(-(((progression[:, None] - station) / 0.20) ** 2))
        self.skin /= self.skin.sum(1, keepdims=True)

    def pose(self, c, transform):
        pos = {}
        for key, (p, _) in self.rest.items():
            if key == "Tongue":
                tip = c["tongue"]
                curl = c["curl"]
                opening = c["jaw"]
                posed = np.zeros_like(p)
                R = np.eye(3)
                offset = np.zeros(3)
                for k, anchor in enumerate(self.pivots):
                    bend = (-0.055 * opening - 0.084 * tip - 0.078 * curl) * [0.24, 0.39, 0.39, 0.76, 1.4][
                        k
                    ]
                    next_R = R @ pitch(bend)
                    offset = (
                        offset
                        + anchor @ (R - next_R).T
                        + R @ [0, -(2.15 * tip + 0.24 * opening), 0.44 * opening]
                    )
                    R = next_R
                    posed += self.skin[:, k, None] * (p @ R.T + offset)
                p = posed
            pos[key] = jaw_space(p, self.jaw_weights[key], transform)
        return pos
