"""Measure light leaks under subdivision, along with non-adjacent triangles."""

from target import HOME
from harness.patch import subset
from harness.closure_band import mouth, lids
from harness.contact import crossings
from harness.optics import shell
from base import triangles, catmull
from raster import raster
from scipy import sparse
import numpy as np


def load(label):
    src = HOME / label
    n = dict(np.load(src / "level0.npz"))
    v = n["v"]
    q = n["q"]
    data = dict(np.load(src / "blink.npz"))
    eyes = {k: data[k] for k in ("Left", "Right")}
    charts = {k: data[k + "rings"] for k in eyes}
    shapes = dict(np.load(src / "face.npz"))
    return v, q, shapes, charts, eyes


def operator(v, q):
    a = q.ravel()
    sides = np.roll(q, -1, axis=1).ravel()
    corners = np.roll(q, -2, axis=1).ravel()
    n = len(v)
    deg = np.bincount(a, minlength=n).astype(float)
    A = sparse.csr_matrix(
        (np.tile([4.0, 1.0], len(a)), (a.repeat(2), np.c_[sides, corners].ravel())),
        shape=(n, n),
    )
    return sparse.diags(1.0 / (deg * (deg + 5))) @ (A + sparse.diags(deg**2))


class Site:
    def __init__(self, v, q, o, width, height, depth, eye=None, level=1, pitch=12):
        self.origin = o
        self.pitch = pitch
        self.w, self.h = int(width * pitch), int(height * pitch)
        self.focus = [(self.w - 1) / 2, (self.h - 1) / 2, 0.0]
        ids, f = subset(
            q,
            np.all(
                abs(v - o) * 1e3 < np.array([width * 0.63, height * 0.7, depth]), axis=1
            ),
            3,
        )
        self.ids = ids
        self.f = f
        self.cage = triangles(f)
        op = sparse.eye(len(ids), format="csr")
        for i in range(level):
            A, f = catmull(op.shape[0], f)
            op = A @ op
        self.op = operator(np.arange(op.shape[0]), f) @ op
        self.tri = triangles(f)
        if eye is not None:
            c, r = eye
            p, t, m = shell(r)
            self.shell = (p + c, t)
            _, _, self.z = self.project(p + c, t)
        else:
            self.shell = None
            self.z = np.zeros((self.h, self.w)) - 0.006

    def project(self, v, tri):
        s = self.pitch * 1e3
        return raster((v - self.origin) * [s, -s, 1] + self.focus, tri, self.w, self.h)

    def score(self, v, only=False):
        sub = v[self.ids]
        refined = self.op @ sub
        _, _, depth = self.project(refined, self.tri)
        active = depth < self.z
        h, w = active.shape
        active[:, : int(0.15 * w)] = False
        active[:, int(0.85 * w) :] = False
        active[: int(0.18 * h)] = False
        active[int(0.82 * h) :] = False
        if not self.shell:
            active[self.z < -0.06] = False
        lines = active.sum(0) / self.pitch
        if only:
            return lines
        result = [
            round(float(active.sum() / self.pitch**2), 3),
            round(float(lines.max()), 3),
        ]
        cnt = len(crossings(sub, self.cage))
        if self.shell is not None:
            p, t = self.shell
            pairs = crossings(
                np.vstack([refined, p]), np.vstack([self.tri, t + len(refined)])
            )
            a, b = (pairs < len(self.tri)).T
            result += [cnt, int((a & b).sum()), int((a != b).sum())]
        else:
            result += [cnt, len(crossings(refined, self.tri))]
        return result


def studies(v, q, eyes, level=1):
    m = Site(v, q, v[474], 75, 24, 17, level=level)
    specimen = HOME / "arch/oral.npz"
    if specimen.exists():
        a = np.load(specimen)
        verts = np.vstack([a["Teeth__base"], a["Gingiva__base"], a["Tongue__base"]])
        from base import T, obj

        faces = np.vstack(
            [
                a["Teeth__q"],
                a["Gingiva__q"] + len(a["Teeth__base"]),
                triangles(obj(T / "tongue/tongue01/tongue01.obj")[2])
                + len(a["Teeth__base"])
                + len(a["Gingiva__base"]),
            ]
        )
        m.z = m.project(verts, faces)[2]
    c, r = eyes["Left"]
    margin = Site(v, q, c, 40, 29, 25, (c, r), level)
    return m, margin


if __name__ == "__main__":
    v, q, shapes, charts, eyes = load("orbit3")
    pro, eye = studies(v, q, eyes)
    print("base", pro.score(v), eye.score(v + shapes["eyeBlinkLeft"]))
    for z in [0.4, 0.7, 1.0, 1.3]:
        for roll in [0.24, 0.40, 0.56, 0.72]:
            w = v.copy()
            mouth(w, q, z, roll)
            keys = {k: a.copy() for k, a in shapes.items()}
            lids(v, q, keys, charts, eyes, roll, z, 0.14, 4)
            print(
                z, roll, pro.score(w), eye.score(v + keys["eyeBlinkLeft"]), flush=True
            )
