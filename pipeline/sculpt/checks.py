"""Measure the reloaded mesh. Never discard missing pixels to improve a score."""

import numpy as np
from depth.rays import face_geometry
from depth.evaluate import summarize, residual
from .evidence import iou


def measure(mesh, views, range_limit, angle_limit=25.0):
    n, _ = face_geometry(mesh.xyz, mesh.faces)
    stats = {}
    for o in views:
        hit, _, z = o.render(mesh.xyz, mesh.faces)
        rendered = hit >= 0
        ok = o.valid & rendered
        depth = residual(o, hit, z)
        angle = np.full(z.shape, np.nan, "f")
        cos = np.einsum("ij,ij->i", n[hit[ok]] @ o.camera.R.T, o.normal[ok])
        angle[ok] = np.degrees(np.arccos(cos.clip(-1, 1)))
        stats[o.name] = dict(
            iou=iou(o.foreground, rendered),
            missed=int((o.foreground & ~rendered).sum()),
            outside=int((rendered & ~o.foreground).sum()),
            depth=summarize(depth, o.valid, range_limit, components=False),
            angle=summarize(angle, o.valid, angle_limit, components=False),
        )
    return stats
