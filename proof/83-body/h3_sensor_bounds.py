"""Falsify a pinhole height stamp on the same axial-edge test as the parallel one."""
import numpy as np

from h3_front_observe import interior, unit


def best_cosine(n, edges):
    """Minimum absolute normal dot edge over the convex hull of edge vectors.

    If the signs disagree, a convex combination is perpendicular. Otherwise
    the triangle inequality bounds the cosine by the smallest corner value.
    That corner is attainable. No interpolation of the targets is required.
    """
    least = np.ones(len(n))
    low,high = np.full(len(n),np.inf),np.full(len(n),-np.inf)
    for edge in edges:
        length = np.linalg.norm(edge,axis=1)
        if not np.isfinite(length).all() or np.any(length<=0):
            raise ValueError("Degenerate edge interval")
        dot = np.einsum("ij,ij->i",n,edge)
        least = np.minimum(least,np.abs(dot)/length)
        low,high = np.minimum(low,dot),np.maximum(high,dot)
    if not np.isfinite(low).all() or not np.isfinite(least).all():
        raise ValueError("Check normals and possible endpoints")
    return np.where((low<=0)&(high>=0),0.,least)


def contradiction(view, *, margin=.001, degrees=5.):
    """Assume every original pixel is a vertex joined by the regular grid.

    Each endpoint ranges independently by ±margin along its own camera ray.
    An incident triangle contains one of the four axial edges. This lower
    bound applies only to the unsplit regular grid. It cannot certify a mesh.
    """
    mask = interior(view.valid,1)
    if not mask.any() or not 0<=margin<np.inf or not 0<=degrees<90:
        raise ValueError("Need interior samples and finite tolerances")
    y,x = np.nonzero(mask)
    camera = view.camera
    if np.max(view.z[view.valid]+margin)*camera.inverse_distance>=1.:
        raise ValueError("Depth interval reaches the camera")
    n = unit(view.normal[mask].astype(float)) @ camera.R
    def corners(u,v):
        raw = view.z[v,u].astype(float)
        return [camera.unproject(np.column_stack([u,v,raw+s])) for s in (-margin,margin)]
    base = corners(x,y)
    best = np.ones(len(y))
    for dx,dy in ((-1,0),(1,0),(0,1),(0,-1)):
        other = corners(x+dx,y+dy)
        best = np.minimum(best,best_cosine(n,(b-a for a in base for b in other)))
    angle = np.degrees(np.arcsin(best.clip(0,1)))
    i = angle.argmax()
    return dict(inside=len(x),valid=int(view.valid.sum()),threshold=degrees,marginMm=1000*margin,
                oneOrMoreDegrees=int((angle>=1).sum()),incompatible=int((angle>degrees).sum()),
                worstXY=[int(x[i]),int(y[i])],worstDegrees=round(float(angle[i]),4))
