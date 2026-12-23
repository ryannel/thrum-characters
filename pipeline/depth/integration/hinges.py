"""Fit differences of slope across shared edges in the original camera.

One row couples two incident triangles. A tilt shared by the two planes
cancels from the difference. Integrate the measured log-height derivative
along each side to predict the turn. No edges are added across gaps.
"""
import numpy as np
from scipy import ndimage, sparse

from . import relief


def pairs(faces,n):
    """Return each internal edge i,j once with the two opposite vertices."""
    if (faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in "iu" or
            not len(faces) or faces.min()<0 or faces.max()>=n):
        raise ValueError("Check triangle indices")
    a = faces.astype(np.int64).ravel()
    b = np.roll(faces,-1,axis=1).ravel()
    key = np.minimum(a,b)*n+np.maximum(a,b)
    order = np.argsort(key,kind="stable")
    ref = key[order]
    if (a==b).any() or (ref[:-2]==ref[2:]).any():
        raise ValueError("Degenerate or nonmanifold hinge")
    use = np.nonzero(ref[:-1]==ref[1:])[0]
    left,right = order[use],order[use+1]
    if (a[left]!=b[right]).any() or (b[left]!=a[right]).any():
        raise ValueError("Adjacent triangles must have consistent winding")
    tip = np.roll(faces,1,axis=1).ravel()
    return a[left],b[left],tip[left],tip[right],left//3,right//3


def rows(cam,xy,faces,field,planes):
    """Screen-space derivative jump in inverse depth across one shared edge.

    Project each tip onto the line through i,j. Its distance from the
    line gives the slope denominator. The projection parameter gives the
    two endpoint weights, even when the foot lies beyond the segment.
    Each slope uses its own two observed endpoint-to-tip integrals.
    """
    if (xy.ndim!=2 or xy.shape[1]!=2 or field.ndim!=3 or field.shape[2]!=3 or
            planes.shape!=(len(faces),3) or
            any(not np.isfinite(x).all() for x in (xy,field,planes))):
        raise ValueError("Check projected surface and local directions")
    n = len(xy)
    i,j,k,l,left,right = pairs(faces,n)
    observed = np.stack([ndimage.map_coordinates(field[:,:,d],xy[:,::-1].T,
                             order=1,mode="constant") for d in range(3)],axis=1).astype(float)
    norm = relief.unit(observed)
    gr,ok = relief.derivatives(cam,xy,norm,minimum=.22)
    ok &= np.linalg.norm(observed,axis=1)>.75
    near = np.minimum((planes[left]*norm[k]).sum(axis=1),(planes[right]*norm[l]).sum(axis=1))
    good = ok[i]&ok[j]&ok[k]&ok[l]&(near>.72)
    for u,v in ((i,k),(j,k),(i,l),(j,l)):
        good &= (norm[u]*norm[v]).sum(axis=1)>.88
    i,j,k,l,near = i[good],j[good],k[good],l[good],near[good]
    d = xy[j]-xy[i]
    length = np.linalg.norm(d,axis=1)
    if (length<1.e-8).any():
        raise ValueError("Degenerate projected edge")
    axis = d[:,::-1]*[1.,-1.]/length[:,None]
    h = cam.inverse_distance
    row = np.zeros((len(i),4))
    z = np.zeros(len(i))
    for sign,op,column in ((1,k,2),(-1,l,3)):
        across = xy[op]-xy[i]
        t = np.einsum("ij,ij->i",d,across)/length**2
        dist = np.einsum("ij,ij->i",axis,across)
        if (sign*dist<=1.e-8).any():
            raise ValueError("A projected hinge folds over")
        v = sign/dist
        row[:,column] = v
        for u,w,q in ((i,1.-t,0),(j,t,1)):
            delta = np.einsum("ij,ij->i",xy[op]-xy[u],.5*(gr[u]+gr[op]))
            row[:,q] -= v*w*np.exp(h*delta)
            z += v*w*cam.scale*(np.expm1(h*delta)/h if h else delta)
    vertices = np.column_stack([i,j,k,l])
    matrix = sparse.csr_matrix((row.ravel(),vertices.ravel(),np.arange(0,4*len(i)+1,4)),
                               shape=(len(i),n))
    # A given change in slope is less informative near a grazing angle.
    height = np.mean(norm[vertices,2],axis=1)
    weight = np.maximum(.05,height)/np.sqrt(1.+((1.-near)/.075)**2)
    return matrix.multiply(weight[:,None]).tocsr(),z*weight
