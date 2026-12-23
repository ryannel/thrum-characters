"""An independently removable root shadow on the real scalp triangulation."""

import numpy as np
from scipy.spatial import cKDTree
import cv2, json
from PIL import Image
from rig import ROOT, unit, normals
from base import ramp


def paint(g, rig, folder):
    rng = np.random.default_rng(907)
    size = 1536
    name = str(g["style"])
    cfg = json.loads((ROOT / "exports" / name / "hair/hair.json").read_text())
    rgb = np.array(cfg["color"])
    center = g["center"]
    guide = g["points"]

    def chart(p):
        d = unit((p - center) / [76.0, 88.0, 98.0])
        angle = np.arccos(np.clip(d[..., 1], -1, 1))
        return 0.5 + unit(d[..., [0, 2]]) * angle[..., None] / 5.58

    verts = rig.skin().astype(float)
    uv = chart(verts)
    roots = guide[:, 0]
    tri = rig.array(rig.p["indices"]).reshape(-1, 3)
    distance = cKDTree(roots).query(verts)[0]
    keep = (distance[tri].min(1) < 16) & (np.ptp(uv[tri], axis=1).max(1) < 0.23)
    ix, remap = np.unique(tri[keep], return_inverse=True)
    ns = normals(verts, tri)
    pix = chart(guide) * size
    brush = np.zeros((size, size), dtype="f")
    image = np.zeros((size, size, 3), "B")
    image[:] = np.uint8(rgb * 0.66)
    # Approximate local root density in a common angular chart. Leave
    # sparse flyaways out of the solid underlayer.
    x, y = np.int32(pix[~g["fine"].astype(bool), 0]).T
    np.add.at(brush, (y, x), 1)
    cover = cv2.GaussianBlur(brush, (0, 0), 17)
    cover = ramp(0.00016, 0.00107, cover)
    for i in rng.permutation(len(guide)):
        point = pix[i]
        arc = np.cumsum(np.r_[0, np.linalg.norm(np.diff(guide[i], axis=0), axis=1)])
        count = max(2, np.searchsorted(arc, 35))
        for j in range(8):
            strand = point[:count] + rng.normal(0, 5, (1, 2))
            color = (rgb * rng.lognormal(-0.2, 0.46)).clip(1, 255)
            cv2.polylines(
                image, [np.int32(strand)], False, color.tolist(), 1, cv2.LINE_AA
            )
    texture = np.dstack((image, np.uint8(255 * cover)))
    Image.fromarray(texture).save(folder / "root.png", compress_level=2)
    uv = uv[ix]
    uv[:, 1] = 1 - uv[:, 1]
    weight = rig.influence(ix[:, None], np.ones((len(ix), 1)))
    np.savez(
        folder / "root.npz",
        v=verts[ix] + 0.235 * ns[ix],
        faces=remap.reshape(-1, 3),
        uv=uv,
        ix=ix,
        **{"skin_" + k: v for k, v in weight.items()},
    )
