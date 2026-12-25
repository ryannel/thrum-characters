"""Inputs, projection controls and calibration of per-ray surface directions."""

import numpy as np
from correspond import ROOT, BASE, ORDER, REF, checksum, read
from crown_contours import photographs
from tooth_address import readings
from source_geometry import points
from harness.stage import invert, apply
from face_angles import observed
from registered import registered, performance
from inspection.crown_address import crown_ids
from inspection.projection import directions, unit
from inspection.ray_support import Observation
from inspection.measure import field
from inspection.plane import Plane
from raster import raster, interp
from mouth import material_rows
from meter102 import synthetic, check
from synthetic102 import key


def read_split():
    net = read(ROOT / ".cache/review101/sourcegeo1/network.json")
    spec, _, shots = readings(net["capture"])
    frames = photographs(net, read(REF)["pairs"], shots)
    hold = {}
    angles = observed(net["records"], "smile")
    rgb = {}
    hashes = {}
    for k in ORDER:
        name = "smile_" + k
        row = frames[name]
        shot, s, parts = shots[name]
        available = s["upper_teeth"].core
        free = (
            s["opening"].core
            & ~s["upper_teeth"].possible
            & ~s["lower_teeth"].possible
            & ~s["tongue"].possible
        )
        labels = np.zeros(available.shape, np.int16)
        overlap = np.zeros_like(available)
        for mask, i, part in zip(row["core"], row["ids"], parts, strict=True):
            if 1 <= abs(i) <= 7:
                if part.arch != 5:
                    raise ValueError("Check upper arch")
                overlap |= mask & (labels != 0)
                labels[mask] = i
        labels[overlap] = 0
        exp = angles[k]
        rr, _ = registered(shot.plane, exp["key"], np.asarray(exp["warp"]))
        val = np.stack([m.valid for m in rr])
        normals = np.stack([m.normal for m in rr])
        phi = row["affine"][:, :2]
        roll = phi * [[1.0, -1.0], [-1.0, 1.0]] / np.sqrt(np.linalg.det(phi))
        normals[..., :2] = normals[..., :2] @ roll.T
        normals[~val] = np.nan
        hold[k] = Observation(row["affine"], available, labels, free, normals)
        rgb[k] = row["rgb"]
        hashes[k] = dict(image=shot.source, labels=net["photos"][name]["stamp"])
    return hold, points(net["photos"], "head", "smile"), rgb, hashes


def draw(v, t, c, affine, size):
    # Rasterise a projective depth whose barycentric interpolation is linear
    # on screen. Convert weights back to the actual triangle afterwards.
    xy = c.project(v)
    xy[:, :2] = apply(invert(affine), xy[:, :2])
    z = xy[:, 2].copy()
    f = 1.0 - c.inverse * z
    if np.min(f) <= 0:
        raise ValueError("Behind camera")
    xy[:, 2] /= f
    hit, b, _ = raster(xy, t, *size)
    w = np.concatenate([1 - b.sum(-1, keepdims=True), b], -1) / f[t[hit]]
    w /= np.sum(w, -1, keepdims=True)
    depth = (w * z[t[hit]]).sum(-1)
    depth[hit < 0] = np.nan
    return hit, w[..., 1:], depth


def mesh_split(hold, cal):
    bench = {}
    depths = {}
    _, pose = next(performance("contour3", ["smile"], 2))
    t, v = pose.tri, pose.action
    n = directions(v, t)
    labels = crown_ids(pose)
    band = material_rows(pose)
    for k, row in hold.items():
        c = cal[k]
        ids, b, z = draw(v, t, c, row.affine, row.ids.shape[::-1])
        part = np.where(ids >= 0, pose.part[ids], 0)
        normal = unit(interp(n, t, ids, b) @ c.R.T).astype("f")
        normal[ids < 0] = np.nan
        code = interp(band, t, ids, b)[..., 0]
        available = part == 5
        free = ((part == 1) & (code < 2.0)) | (part == 8)
        bench[k] = Observation(
            row.affine,
            available,
            np.where(available, labels[ids], 0),
            free,
            np.stack([normal, normal]),
        )
        depths[k] = z
    pivot = np.mean([v[np.unique(t[labels == j])].mean(0) for j in [-1, 1]], axis=0)
    return bench, pivot, depths, pose.sha


def repeated(meta, c, affine, shape):
    name = key(meta["pose"], meta["view"])
    root = BASE / "sensor1" / name / "portrait"
    receipts = [check(root, t, meta["sha"]) for t in ("normal", "pointmap")]
    box = meta["box"]
    # A sensor crop uses the same camera pixel pitch. Translate into the
    # parent exposure, then sample the common metric grid. Recover directions
    # in the physical camera basis after field() handles roll.
    l = np.sqrt(np.linalg.det(affine[:, :2]))
    ratio = affine[:, :2] / l
    if not np.allclose(ratio @ ratio.T, np.eye(2), atol=1.0e-6):
        raise ValueError("Check image registration")
    warp = np.column_stack([ratio.T, ratio.T @ (np.asarray(box[:2]) - affine[:, 2])])
    pitch = 1.0 / c.focal
    plane = Plane(
        l * (np.array(shape[::-1]) - 1.0) * 0.5, pitch, shape[::-1], l * pitch
    )
    with np.load(root / "normal.npz") as g, np.load(root / "pointmap.npz") as p:
        obs = [
            field(plane, warp, meta["size"], g["normal" + s], p["pointmap" + s])
            for s in ("", "_flip")
        ]
    vals = np.stack([r.valid for r in obs])
    z = np.stack([r.z for r in obs])
    n = np.stack([r.normal for r in obs])
    n[..., :2] = n[..., :2] @ (ratio * [[1.0, -1.0], [-1.0, 1.0]]).T
    n[~vals] = np.nan
    z[~vals] = np.nan
    return n, z, [r["data"] for r in receipts]


def estimated(bank, cams, sha, mode="grin"):
    from dataclasses import replace

    if mode not in ("grin", "opposite", "close"):
        raise ValueError("Requires a smiling control")
    meta = synthetic()
    out, depths, stamps = {}, {}, {}
    for k, b in bank.items():
        raw = meta[key(mode, k)]
        if raw["subject"]["asset"] != sha:
            raise ValueError("Check model against render")
        n, z, fingerprint = repeated(raw, cams[k], b.affine, b.ids.shape)
        depths[k] = z
        stamps[k] = fingerprint
        out[k] = replace(b, normal=n)
    return out, depths, stamps
