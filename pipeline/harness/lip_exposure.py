"""An oral margin follows skin in front of a fixed dental row.

Only fully observed, approximately frontal meridians constrain clearance.
The reference supplies an exposure (a difference between two boundaries)
and the rig supplies the unoccluded tooth edge in the same camera.
"""

import numpy as np
from harness.oral_pressure import weights
from inspection.exposure_lines import Extent, stations
from raster import raster


def line_rows(cavity, teeth, projected, raw_tooth, columns, step, upper):
    photo = Extent.read(cavity, columns, step)
    hit = Extent.read(teeth, columns, step)
    live = Extent.read(projected, columns, step)
    rigid = Extent.read(raw_tooth, columns, step)
    if upper:
        given = hit.stop - photo.start
        fixed = rigid.stop
        correction = fixed - live.start - given
        lip = live.start / step - 1.0
        shift = fixed - hit.stop
    else:
        given = photo.stop - hit.start
        fixed = rigid.start
        correction = given - (live.stop - fixed)
        lip = live.stop / step
        shift = fixed - hit.start
    return lip, correction, given, shift


def rows(
    surf,
    shot,
    seg,
    points,
    pic,
    current,
    *,
    arches,
    scale,
    width=31.0,
    max_shift=3.0,
    step_limit=2.0
):
    if (
        shot.split != "fit"
        or not set(arches) <= {"upper", "lower"}
        or scale < 0.0
        or not np.isfinite(scale)
        or not 0.0 < max_shift < 10.0
        or not 0.0 < step_limit < 10.0
        or current.shape != (surf.op.shape[1], 3)
    ):
        raise ValueError("Check exposure constraints")
    if shot.profile or abs(shot.camera.R[2, 0]) > 0.26 or not scale or not arches:
        return []
    step = shot.plane.step
    seg_open = seg["opening"]
    if seg_open.split_dice < 0.75 or seg_open.likely.sum() < 60:
        return []
    cols = stations(seg_open.likely, step, width=width)
    material = shot.plane.clip(shot.camera.project(points))
    result = []
    for arch in arches:
        ref = seg[arch + "_teeth"]
        if ref.split_dice < 0.48:
            continue
        upper = arch == "upper"
        slot = 5 if upper else 6
        complete = (
            raster(material, surf.tri[surf.part == slot], *shot.plane.size)[0] >= 0
        )
        y, d, span, shift = line_rows(
            seg_open.likely,
            ref.likely,
            pic.regions["opening"],
            complete,
            cols,
            step,
            upper,
        )
        confident = ref.core[:, cols].sum(0) * step
        other = ref.possible[:, cols].sum(0) * step
        good = (
            np.isfinite(y + d)
            & (y >= 1.0)
            & (y < pic.hit.shape[0] - 1.0)
            & (span < 18.0)
            & (span > 0.4)
            & (confident > 0.32)
            & (abs(shift) <= max_shift)
        )
        if not good.any():
            continue
        x = cols[good]
        yy = np.rint(y[good]).astype(int)
        neigh = yy + (1 if upper else -1)
        use = pic.skin[yy, x] & (pic.z[yy, x] >= pic.z[neigh, x] - 0.7)
        if not use.any():
            continue
        hits = pic.hit[yy[use], x[use]]
        tri = surf.tri[hits]
        uv = pic.bc[yy[use], x[use]]
        bc = np.c_[1.0 - uv.sum(1), uv]
        basis = weights(tri, bc, surf.n) @ surf.op
        anchor = np.einsum("ni,nij->nj", bc, points[tri])
        axis = shot.camera.differential(anchor)[:, 1, :] * shot.plane.pitch
        matrix = surf.system.matrix(basis, axis)
        delta = np.clip(d[good][use], -step_limit, step_limit)
        target = matrix @ current.ravel() + delta
        certainty = np.sqrt(confident[good][use] / other[good][use])
        f = scale * np.sqrt(step) * certainty * ref.split_dice
        ok = np.asarray(basis.sum(1)).ravel() > 0.7
        if ok.any():
            result.append(
                (matrix[ok].multiply(f[ok, None]).tocsr(), target[ok] * f[ok])
            )
    return result
