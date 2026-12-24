"""Compare neutral anatomical starting assets at their supplied resolutions."""

import json
import numpy as np
from base import T, obj, triangles, catmull
from harness.space import base, BODY
from library import ASSETS, STORE
from studio import board, render, save


def samples():
    v = base()[:BODY] * 1000
    _, _, q, _, g = obj(T / "base.obj")
    q = q[g["body"]]
    stencil, f = catmull(len(v), q)
    yield "HM08", stencil @ v, triangles(f)
    for name, file, key, idx, scale in (
        ("MHR", "mhr", "base_shape", "faces", 10),
        ("SOMA", "SOMA_neutral", "mean", "triangles", 10),
        ("Blender male", "studio-male", "v3", "t3", 1000),
        ("Blender female", "studio-female", "v3", "t3", 1000),
    ):
        with np.load(ASSETS / (file + ".npz")) as data:
            yield name, data[key].astype(float) * scale, data[idx].astype("i4")


def compare():
    log = {}
    heads = []
    details = []
    for name, v, t in samples():
        y = v[:, 1].max()
        n = v[v[:, 1] > y - 180]
        nose = n[n[:, 2].argmax()]
        tri = t[v[t, 1].min(1) > y - 298]
        mid = v[tri].mean(1)
        step = np.linalg.norm(v[tri[:, 1]] - v[tri[:, 0]], axis=1)
        dist = np.linalg.norm(mid - nose, axis=1)
        center = np.array([0, y - 131, nose[2] - 89])
        log[name] = dict(
            vertices=len(v),
            triangles=len(t),
            head=len(tri),
            faceMedianMm=round(float(np.median(step[dist < 85])), 2),
        )
        heads.append(
            render(v, tri, center, span=302, size=(400, 475), yaw=-35, pitch=-6)
        )
        details.append(
            render(
                v,
                tri,
                [61, y - 122, nose[2] - 109],
                span=112,
                size=(400, 475),
                yaw=-104,
                pitch=-5,
                light=58,
            )
        )
    print(log)
    save(
        board(
            [heads, details],
            list(log),
            "Neutral forms   /   identical lights, matched scale",
        ),
        STORE / "anatomy.jpg",
        2150,
    )
    (STORE / "anatomy.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    compare()
