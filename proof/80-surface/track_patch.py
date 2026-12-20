"""Replay a fixed native neighbourhood on a sequence of exported surfaces.

The anchor is a 3-D point from a recorded failure. Its coordinates are only
used for inspection and never passed to any fitting code. Every candidate
is rendered through the stored camera with the same samples and masks.
"""

from argparse import ArgumentParser
import csv
from pathlib import Path
import numpy as np
from assessment import read, sha, require, name, CACHE_ROOT
from surface_support import sensor
from depth.section import raster_camera
from depth.shell.surface import normals
from raster import interp
from base import unit
from clay.neutral_export import read as read_glb


def observe(v, t, n, camera, vd, vn, z, rgb, centre, half):
    offset = np.maximum(0, np.rint(centre).astype(int) - half)
    end = np.minimum(np.array(vd.shape[::-1]), np.rint(centre).astype(int) + half + 1)
    w, h = end - offset
    if w < 1 or h < 1:
        raise ValueError("No field of view at anchor")
    crop = tuple(slice(a, b) for a, b in zip(offset[::-1], end[::-1]))
    q = camera.project(v)
    q[:, :2] -= offset
    c = camera.resample(1.0, origin=offset)
    hit, b, d = raster_camera(c, np.float32(q), t, int(w), int(h), exterior_only=True)
    visible = hit >= 0
    a = visible & vn[crop]
    f = visible & vd[crop]
    if not a.any() or not f.any():
        raise ValueError("No common samples")
    obs = unit((rgb[crop][a].astype("f") - 127.5) / np.float32([-127.5, 127.5, 127.5]))
    model = unit(interp(np.float32(n @ camera.R.T), t, hit[a], b[a]))
    theta = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", obs, model), -1.0, 1.0)))
    diff = d[f] - z[crop][f]
    return dict(
        x=int(offset[0]),
        y=int(offset[1]),
        w=int(w),
        h=int(h),
        depthPixels=int(vd[crop].sum()),
        missedDepth=int((vd[crop] & ~visible).sum()),
        normalPixels=int(vn[crop].sum()),
        missedNormals=int((vn[crop] & ~visible).sum()),
        medianAngle=float(np.median(theta)),
        p95Angle=float(np.percentile(theta, 95)),
        p99Angle=float(np.percentile(theta, 99)),
        peakAngle=float(theta.max()),
        within10=float((theta <= 10.0).sum() / vn[crop].sum()),
        above30=int((theta > 30.0).sum()),
        medianSigned=float(np.median(diff)),
        medianAbs=float(np.median(abs(diff))),
        p95Abs=float(np.percentile(abs(diff), 95)),
    )


def trace(receipt, tags, views, *, seed=137, radius=0.3):
    person = name(receipt["case"])
    root = CACHE_ROOT / "sheets" / person / f"{seed}-clean"
    folder = root / name(tags[0]) / "sculpt"
    base = read(folder / "card.json")
    require(
        base["key"] == receipt["export"]
        and base["neutralGlb"]["sha256"] == receipt["file"],
        "Wrong failing export",
    )
    span = read(root / "registered/cameras.json")["span"]
    p = np.asarray(receipt["point"])
    rows = []
    for view in views:
        c, _, vd, vn, z, rgb, audit = sensor(root, person, base, view, folder)
        centre = c.project(p)[:2]
        frames = [(tag, root / name(tag) / "sculpt") for tag in tags]
        for tag, where in frames:
            card = read(where / "card.json")
            require(
                all(base[k] == card[k] for k in ("sheet", "cameras", "range")),
                "Changed frame",
            )
            glb = where / "head.glb"
            require(
                sha(glb) == card["neutralGlb"]["sha256"]
                and card["key"] == card["neutralGlb"]["viewerMesh"],
                "GLB mismatch",
            )
            v, t, _ = read_glb(glb)
            stats = observe(
                v,
                t,
                normals(v, t),
                c,
                vd,
                vn,
                z,
                rgb,
                centre,
                round(span * c.scale * radius),
            )
            rows.append(
                dict(
                    person=person,
                    view=view,
                    anchor=base["key"],
                    tag=tag,
                    export=card["key"],
                    source=audit["source"],
                    **stats,
                )
            )
            print(
                view,
                tag,
                *(
                    round(stats[x], 2)
                    for x in (
                        "p95Angle",
                        "peakAngle",
                        "above30",
                        "medianSigned",
                        "missedNormals",
                    )
                ),
                flush=True,
            )
    return rows


if __name__ == "__main__":
    a = ArgumentParser(description=__doc__)
    a.add_argument("anchor", type=Path)
    a.add_argument("tags", type=name, nargs="+")
    a.add_argument("--views", type=name, nargs="+", required=True)
    a.add_argument("--seed", type=int, default=137)
    a.add_argument("--radius", type=float, default=0.3)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    rows = trace(
        read(args.anchor), args.tags, args.views, seed=args.seed, radius=args.radius
    )
    with args.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
