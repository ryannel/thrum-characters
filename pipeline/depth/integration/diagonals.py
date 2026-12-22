"""Choose a diagonal in intact regular cells of a projected surface."""
from dataclasses import dataclass

import numpy as np

from ..rays import face_geometry


@dataclass
class Cells:
    """Faces and vertices of each intact square, in camera row order."""
    y: np.ndarray
    x: np.ndarray
    rows: np.ndarray
    corners: np.ndarray


def cells(faces, visible, interior):
    """Find both original stamp triangles. Never repair half cells or cuts.

    The first visible.sum() vertices are a row-major stamp. Its triangles
    run top left, bottom right, top right and top left, bottom left,
    bottom right. Allow cyclic permutations within a face.
    """
    if (visible.ndim!=2 or min(visible.shape)<2 or visible.dtype!=bool or
            interior.shape!=visible.shape or interior.dtype!=bool or (interior&~visible).any() or
            faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in "ui" or
            not len(faces) or faces.min()<0):
        raise ValueError("Check stamp and editable samples")
    h,w = visible.shape
    vertices = np.flatnonzero(visible)
    ids = np.flatnonzero(faces.max(axis=1)<len(vertices))
    v = vertices[faces[ids]]
    first = v.argmin(axis=1)
    ordered = np.take_along_axis(v,(first[:,None]+np.arange(3))%3,axis=1)
    base,right,left = ordered.T
    first = (base%w<w-1)&(base//w<h-1)
    def slot(sel):
        choices = base[first&sel]
        if len(np.unique(choices))!=len(choices):
            raise ValueError("Two faces claim the same half cell")
        table = np.full(visible.size,-1,dtype=np.int64)
        table[choices] = ids[first&sel]
        return table.reshape(visible.shape)[:-1,:-1]
    a = slot((right==base+w+1)&(left==base+1))
    b = slot((right==base+w)&(left==base+w+1))
    ok = interior[:-1,:-1]&interior[1:,:-1]&interior[:-1,1:]&interior[1:,1:]
    y,x = np.nonzero(ok&(a>=0)&(b>=0))
    index = np.full(visible.size,-1,dtype=np.int64)
    index[vertices] = np.arange(len(vertices))
    corners = index[(y*w+x)[:,None]+[0,1,w,w+1]]
    return Cells(y,x,np.column_stack([a[y,x],b[y,x]]),corners)


def difference(z, k):
    """Centre depth change between triangulations of a projected unit square.

    The centre is the only new crossing. Inverse depth is affine on each
    half. Return the axial difference at this crossing in physical units.
    """
    if z.ndim!=2 or z.shape[1]!=4 or not np.isfinite(z).all() or not np.isfinite(k) or k<0 or (z*k>=1).any():
        raise ValueError("Check the four depths and inverse camera distance")
    w = z/(1.-k*z)
    def middle(i,j):
        a = .5*(w[:,i]+w[:,j])
        return a/(1.+k*a)
    return np.abs(middle(0,3)-middle(1,2))


def choose(camera, xyz, faces, group, measured, *, method="corner", cap=.25):
    """Evaluate both triangulations without a depth update or a ray tie-break.

    Compare the worst of the six face-to-corner angles. The alternative
    length rule is an explicit control. In either case leave an ambiguous
    crossing intact if the centre shift exceeds cap reference pixels.
    """
    v,rows = group.corners,group.rows
    if (method not in ("corner","length") or not np.isfinite(cap) or cap<=0 or
            xyz.ndim!=2 or xyz.shape[1]!=3 or measured.ndim!=2 or measured.shape[1]!=3 or
            not len(v) or v.min()<0 or v.max()>=min(len(xyz),len(measured)) or
            faces.ndim!=2 or faces.shape[1]!=3 or rows.shape!=(len(v),2) or
            rows.min()<0 or rows.max()>=len(faces)):
        raise ValueError("Check measured grid and intact cells")
    existing = faces[rows]
    original = v[:,[[0,3,1],[0,2,3]]]
    candidates = v[:,[[0,2,1],[1,2,3]]]
    if not np.array_equal(np.sort(existing,axis=2),np.sort(original,axis=2)):
        raise ValueError("The two triangles do not match these corners")
    points = camera.project(xyz)[v]
    if (not np.isfinite(points).all() or
            np.max(abs(points[:,:,0]-group.x[:,None]-[0,1,0,1]))>.001 or
            np.max(abs(points[:,:,1]-group.y[:,None]-[0,0,1,1]))>.001):
        raise ValueError("Expected registered projected cells")
    delta = difference(points[:,:,2]-camera.offset[2],getattr(camera,"inverse_distance",0.))
    limit = cap/camera.scale
    if method=="length":
        def distance(i,j):
            return np.linalg.norm(xyz[v[:,i]]-xyz[v[:,j]],axis=1)
        prefer = distance(1,2)<distance(0,3)
    else:
        def score(t):
            planes = face_geometry(xyz,t.reshape(-1,3))[0]@camera.R.T
            observations = measured[t].astype(float)
            length = np.linalg.norm(observations,axis=3)
            if not np.isfinite(length).all() or (length<1.e-6).any():
                raise ValueError("Missing or invalid direction in cell")
            cos = np.einsum("ijk,ijlk->ijl",planes.reshape(-1,2,3),observations)/length
            return cos.min(axis=(1,2))
        prefer = score(candidates)>score(original)+1.e-12
    change = prefer&(delta<=limit)
    output = faces.copy()
    output[rows[change]] = candidates[change]
    return output,change,delta
