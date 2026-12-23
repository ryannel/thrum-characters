"""Two camera-space controls on a common projected triangle chart.

One interpolates measured ranges only. The other integrates tangent planes
without a range observation. Both are open surfaces. In particular a pair
of overlapping boundaries does not imply the same order in the two fits.
"""
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu

from . import projective, ray_height


def depth_only(xy, values, support):
    """Read the depth field at chart points. Only extend missing border support."""
    if (xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all() or
            values.shape!=support.shape or values.ndim!=2 or support.dtype!=bool or
            not support.any() or not np.isfinite(values[support]).all()):
        raise ValueError("Check projected samples and depth coverage")
    closest = ndimage.distance_transform_edt(~support,return_distances=False,return_indices=True)
    full = values[tuple(closest)].astype(float)
    return ndimage.map_coordinates(full,xy[:,::-1].T,order=1,mode="nearest")


def normal_only(camera,xy,faces,normals,origin,*,minimum=.10,block=160000):
    """Integrate one direction per triangle. No depth term or initial surface.

    With h = -log(1-k z)/k the slope in pixels is (-nx,ny) / (scale * c),
    where c is the normal's dot product with the ray towards the eye at
    unit axial distance. Solve the area-weighted least squares problem in
    the two gradient coordinates. Downweight grazing incidences and cap
    their projection. Opposite directions have no finite visible slope.

    There is one unconstrained constant per connected component. This
    control requires a single connected sheet. Centre the solution once
    on the median of the supplied reference indices, at the camera plane.
    """
    count=len(xy)
    if (xy.shape!=(count,2) or faces.ndim!=2 or faces.shape[1]!=3 or
            faces.dtype.kind not in "ui" or not len(faces) or faces.min()<0 or faces.max()>=count or
            normals.shape!=faces.shape or not np.isfinite(normals).all() or
            not np.allclose(np.linalg.norm(normals,axis=1),1.,atol=.00001) or
            origin.shape!=(count,) or origin.dtype!=bool or not origin.any() or
            not 0.<minimum<1. or not isinstance(block,int) or block<1):
        raise ValueError("Check camera-plane control inputs")
    k=ray_height._distance(camera)
    system=sparse.csr_matrix((count,count))
    rhs=np.zeros(count)
    capped=back=0
    for start in range(0,len(faces),block):
        part=slice(start,start+block)
        f=faces[part]
        n=normals[part]
        centre=xy[f].mean(axis=1)-camera.center
        slopes=n[:,:2]*[-1.,1.]
        cosine=n[:,2]+np.einsum("ij,ij->i",centre,slopes)*(k/camera.scale)
        capped+=int(np.sum((cosine>0.)&(cosine<minimum)))
        back+=int((cosine<=0.).sum())
        # Keep a weak completion term in unsupported triangles, with no
        # observation there. It cannot transport heights across an open cut.
        slopes[cosine<=0.]=0.
        slopes/=np.maximum(minimum,cosine[:,None])*camera.scale
        coeff,area=projective.coefficients(xy,f,camera)
        # The projection matrix returns (-dh/dx, +dh/dy). The derivative
        # on the right is for x increasing rightwards, y increasing down.
        grad=coeff[:,:2]
        grad[:,0]*=-1.
        weight=area*np.clip(cosine,minimum,1.)**2
        lap=(grad.transpose(0,2,1)@grad)*weight[:,None,None]
        force=np.einsum("ijk,ij->ik",grad,slopes)*weight[:,None]
        rhs+=np.bincount(f.ravel(),weights=force.ravel(),minlength=count)
        rows,cols=(np.broadcast_to(z,lap.shape).ravel() for z in (f[:,:,None],f[:,None,:]))
        system+=sparse.csr_matrix((lap.ravel(),(rows,cols)),shape=(count,count))
    if sparse.csgraph.connected_components(system,directed=False,return_labels=False)!=1:
        raise ValueError("Each disconnected component needs its own reference plane")
    # Fix one null direction, solve, then remove the arbitrary choice of pin.
    fixed=int(np.argmax(system.diagonal()))
    system[fixed,fixed]+=1.
    # The pinned system is symmetric positive definite. Dynamic row
    # pivoting causes heavy fill on highly subdivided triangles at cuts.
    lu=splu(system.tocsc(),permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.,
            options=dict(SymmetricMode=True))
    h=lu.solve(rhs)
    if np.linalg.norm(system@h-rhs)>1.e-7*max(np.linalg.norm(rhs),1.e-10):
        raise ValueError("Check normal-equation residual")
    if not np.isfinite(h).all():
        raise ValueError("Invalid normal integration")
    h-=np.median(h[origin])
    return ray_height.decode(camera,h),dict(grazing=capped,unsupported=back,minimum=minimum)
