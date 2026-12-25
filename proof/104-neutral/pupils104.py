"""Neutral eye observations for the two fixed globe attachments."""

import numpy as np
from neutral104 import read, IMAGES, checksum, draw
from inspection.records import signature


def targets(session, mesh, weight, without=()):
    if not 0 < weight <= 20 or set(without) - set(session.plates):
        raise ValueError("Check eye settings")
    eyes = np.unique(mesh.tri[(mesh.part >= 2) & (mesh.part <= 4)])
    pupils = np.unique(mesh.tri[mesh.part == 4])
    v = mesh.neutral
    groups = {}
    for name, q in (("L", 1.0), ("R", -1.0)):
        ix = eyes[q * v[eyes, 0] > 0]
        ids = pupils[q * v[pupils, 0] > 0]
        if len(ids) < 4:
            raise ValueError("Missing pupil")
        groups[name] = (ix, v[ids].mean(0))
    image = {}
    if session.meta["mode"] == "photo":
        src = read(IMAGES / "eyesfix1" / "eye.json")
        if src["source"] != checksum(IMAGES / "skullcheck3" / "pairs.json"):
            raise ValueError("Check registration")
        for code, rec in src["observations"]["neutral"].items():
            k, side = code.split("_")
            if k not in session.plates or k in without or rec["status"] != "supported":
                continue
            if session.plates[k].pins["source"] != rec["source"]:
                raise ValueError("Check neutral")
            image.setdefault(k, {})[side] = rec["registered"]
    else:
        # A controlled ideal label. Use only visible pixels on the target
        # neutral. Never pass the truth's pose or geometry to the fitter.
        geom = session.mesh
        for k, r in session.plates.items():
            if k in without:
                continue
            pl = r.plane
            screen = draw(
                session.starts["individual"][k], pl, geom.neutral, geom.tri, geom.part
            )
            i, j = np.where(screen.part == 4)
            x = geom.neutral[geom.tri[screen.hit[i, j], 0], 0]
            for side, q in (("L", 1.0), ("R", -1.0)):
                selected = x * q > 0
                if selected.sum() < 2:
                    continue
                center = np.c_[j, i][selected].mean(0)
                sensor = pl.center + (center - (np.array(pl.size) - 1.0) * 0.5) * (
                    pl.step / pl.pitch
                )
                image.setdefault(k, {})[side] = sensor.tolist()
    if not image:
        raise ValueError("Missing neutral observations")
    return (groups, image, weight), dict(
        weight=weight,
        target=signature(image),
        count=sum(len(t) for t in image.values()),
        excluded=list(without),
    )
