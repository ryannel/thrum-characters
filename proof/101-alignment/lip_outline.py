"""Camera constraints for both dry lip borders and the seen profile."""

import numpy as np
from scipy import sparse
from cache100 import valid
from harness.lid_motion import Planes
from harness.silhouette_motion import studio_edge
from mouth import measured, CACHE, read, infer
import cv2
from scipy import ndimage
from scipy.spatial import cKDTree


def extended(c, source):
    shot = c.shot
    src = CACHE / valid(source)
    prob, sup, _ = measured(src, read(src / "probes.json"), shot)
    pitch = shot.plane.step
    dry = infer(prob, (1, 2, 3, 4, 5, 6, 7), sup.shape, sup)
    ext = cv2.morphologyEx(
        dry.likely.astype("B"), cv2.MORPH_CLOSE, np.ones((13, 13), "B")
    ).astype(bool)
    c.dry = c.level(ext, pitch)
    c.vern = dry.split_dice
    c.outside = []
    if not c.profile:
        return
    w, h = shot.plane.size
    k = c.profile
    edge = studio_edge(shot.rgb[:, ::k], (0, 0, w, h))
    if k < 0:
        edge = w - 1 - edge
    valid_rows = np.isfinite(edge)
    y = np.arange(h)
    x = np.rint(np.nan_to_num(edge)).astype(int)
    a = np.stack([x - k * int(q / pitch) for q in [0.3, 0.64, 1.0, 1.5]]).clip(0, w - 1)
    for tag in [1, 2]:
        appearance = infer(prob, (tag,), sup.shape, sup)
        active = valid_rows & (appearance.likely[y[None, :], a].sum(0) >= 2)
        where = np.flatnonzero(active)
        if len(where) < 8:
            continue
        pos = np.c_[edge[where], where] * pitch
        pos[:, 0] = ndimage.gaussian_filter1d(pos[:, 0], 1.6)
        c.outside.append((tag, pos))


def flank_planes(f, i, guard, ds, cones, B, gain=1.0, outer=3.0):
    live = guard.mobile
    base = f.L[:, live]
    current = f.L @ (guard.v[i] + ds[i])
    rows = []
    rhs = []
    step = ds[i, live].ravel()
    for c in cones:
        if c.vern < 0.67:
            continue
        sh = c.shot
        pitch = sh.plane.step
        cam = sh.camera
        if not c.profile or c.side:
            cut = B[:, :, 1:-1] if c.profile else B
            L = 0.5 * (base[cut[:, 7].ravel()] + base[cut[:, 8].ravel()])
            p = 0.5 * (current[cut[:, 7].ravel()] + current[cut[:, 8].ravel()])
            use = abs((p - f.seam)[:, 0]) > 12 if c.profile else np.ones(len(p), bool)
            if c.side:
                use &= c.side * (p - f.seam)[:, 0] > 3
            d, g = c.sample(c.dry, p)
            use &= (abs(d) < 8.0) & (np.linalg.norm(g, axis=1) > 0.38)
            a = Planes(live.sum()).matrix(L[use], g[use])
            factor = outer * (0.69 if c.profile else 1.0 if c.front else 0.74)
            rows.append(a * factor)
            rhs.append(factor * (a @ step - np.clip(d[use], -3.0, 3.0)))
        if not c.profile:
            continue
        for tag, line in c.outside:
            # Only central lip can outline the face once projected in profile.
            sel = B[0, 2:9, 0 if tag == 1 else 19]
            p = current[sel]
            image = sh.plane.uv(cam.project(p)[:, :2]) * pitch
            jac = cam.differential(p) * sh.plane.pitch
            # Ordered, bidirectional. Camera only supplies in-plane constraints.
            for reverse in [False, True]:
                if reverse:
                    ii = np.arange(0, len(line), max(1, round(0.8 / pitch)))
                    dist, jj = cKDTree(image).query(line[ii])
                else:
                    jj = np.arange(len(sel))
                    dist, ii = cKDTree(line).query(image)
                good = dist < 6.0
                factor = gain * (0.65 if reverse else 1.0)
                hold = np.clip(1.0 - dist[good] / 10.0, 0.38, 1.0)
                vec = line[ii[good]] - image[jj[good]]
                wts = np.repeat(hold * factor, 2)
                direction = jac[jj[good]].reshape(-1, 3)
                op = Planes(live.sum()).matrix(
                    base[np.repeat(sel[jj[good]], 2)], direction
                )
                rows.append(op.multiply(wts[:, None]))
                rhs.append((op @ step + np.clip(vec.ravel(), -2.7, 2.7)) * wts)
    if not rows:
        return sparse.csr_matrix((0, len(step))), np.zeros(0)
    return sparse.vstack(rows, format="csr"), np.concatenate(rhs)
