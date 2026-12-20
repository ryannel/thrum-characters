import cv2
import numpy as np


def pins(t, hit, domain):
    """Vertices carrying the observed outer silhouette in one camera.

    The test uses the full pixel grid, including its crop boundaries.
    Internal occlusion edges have foreground on both sides. A renderer
    miss or an overhang outside the measured outline gets no authority.
    """
    inside = hit >= 0
    boundary = cv2.erode(
        inside.astype('uint8'), np.ones((3, 3), 'uint8'), borderValue=0
    ) == 0
    tri = hit[domain & inside & boundary]
    return np.unique(t[tri])


def bounds(v, t, images):
    from depth.section import raster_camera

    held = np.zeros(len(v), dtype=bool)
    for e in images:
        c = e.camera
        hit, _, _ = raster_camera(
            c, np.float32(c.project(v)), t, *e.domain.shape[::-1], exterior_only=True
        )
        held[pins(t, hit, e.domain)] = True
    return held


def support_envelope(x, amount, radius):
    """Minimum smooth local lift which covers all positive requests.

    A sample's surface support is shared in three dimensions. A coarse
    bound per spatial cell accelerates the search. Keep the true sample
    position and expand its radius by the cell's diagonal to avoid
    understating the displacement requested at a collapsed neighbour.
    """
    from scipy.spatial import cKDTree

    active = np.flatnonzero(amount > 0)
    if not len(active):
        return np.zeros(len(x), dtype="f")
    centres = x[active]
    width = radius / 5.0
    q = np.floor((centres-x.min(axis=0))/width).astype("i")
    cells = np.ravel_multi_index(q.T, (q.max(axis=0)+1))
    by_value = np.argsort(-amount[active], kind="stable")
    unique = np.unique(cells[by_value],return_index=True)[1]
    chosen = active[by_value[unique]]
    tree=cKDTree(x)
    out = np.zeros(len(x),dtype="f")
    reach = np.sqrt(3.0)*width
    for i in chosen:
        neighbourhood=tree.query_ball_point(x[i], radius+reach)
        ind=np.asarray(neighbourhood, dtype="i")
        d=np.linalg.norm(x[ind]-x[i],axis=1)
        w=np.maximum(0,(d-reach)/radius)
        out[ind]=np.maximum(out[ind],amount[i]*np.maximum(0,1.0-w*w)**3)
    return out


def restore(v, delta, axis, mask, span, reach=.36, factor=1.0):
    # Observed support can move outward. When a point would recede,
    # move an entire neighbourhood up under it rather than keeping a ridge.
    depth=np.sum(axis*delta,axis=1)
    lift=support_envelope(v/span,np.maximum(0,-depth)*mask,reach)
    return delta + factor*lift[:,None]*axis


def contours(v, t, images, span, *, blur=.038, reach=.16, limit=.052, pitch=.007):
    """Fixed sensor width residual at the frontmost contour in each view."""
    from depth.shell.occluding import outline, match_outline
    from depth.shell.outline import constraints
    from depth.section import raster_camera

    result = []
    for e in images:
        c, mask, _, z, _, _, _ = constraints(e, pitch*span)
        hit, _, d = raster_camera(c, np.float32(c.project(v)), t, *mask.shape[::-1], exterior_only=True)
        width = max(1.0, c.scale*span*blur)
        a = outline(hit>=0, d, c.scale, radius=width)
        b = outline(mask, z, c.scale, radius=width)
        bound = match_outline(a, b, c, span, reach=reach, limit=limit)
        if bound is not None:
            p, axis, distance, weight = bound
            align = abs(e.camera.R[2] @ images[0].camera.R.T).max()
            result.append((p,axis,distance,weight * e.gain,align))
    return result


def support(v, trace, span, *, radius=.24, penalty=.42, secondary=.3, strength=1.):
    """Spread each outer width over the neighbourhood that supports it."""
    from depth.shell.envelope import interpolate
    from base import ramp

    if not trace:
        return np.zeros_like(v)
    rows=[]
    for p, direction, value, weight, align in trace:
        priority = secondary + (1.-secondary)*ramp(.76,.97,align)
        rows.append((p, direction, value, priority*weight))
    return strength*interpolate(v, rows, radius*span, penalty)

