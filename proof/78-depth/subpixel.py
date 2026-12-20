"""Known camera silhouettes from exact projected edge crossings.

A pixel square touched by a triangle either has its centre inside or is
touched by an edge. A straight edge meets a cell on an endpoint or at
a vertical or horizontal pixel boundary. Count both sides of exact ties.
This construction is available only on the synthetic meshes.
"""
from common import np


def coverage(projected,t,centres):
    p = projected[:,:2].astype(float)+.5
    h,w = centres.shape
    if np.any((p<1.)|(p>=[w-1.,h-1.])):
        raise ValueError('Expected a complete mesh inside the control frame')
    out = centres.copy()
    # Use one copy of each undirected edge.
    edges = np.vstack((t[:,[0,1]],t[:,[1,2]],t[:,[0,2]]))
    edges.sort(axis=1)
    ids = np.unique(edges[:,0].astype(np.int64)*len(p)+edges[:,1])
    a,b = p[ids//len(p)],p[ids%len(p)]
    eps = 32.*np.finfo(float).eps*max(w,h)
    for di in (-eps,eps):
        for dj in (-eps,eps):
            out[(p[:,1]+di).astype(int),(p[:,0]+dj).astype(int)] = True
    for axis in (0,1):
        x,y = a[:,axis],b[:,axis]
        start = np.ceil(np.minimum(x,y)).astype(int)
        end = np.floor(np.maximum(x,y)).astype(int)
        count = np.where(x!=y,np.maximum(0,end+1-start),0)
        lines = np.repeat(np.arange(len(a)),count)
        grid = (start+count-count.cumsum())[lines]+np.arange(len(lines))
        alpha = (grid-x[lines])/(y[lines]-x[lines])
        coord = a[lines,1-axis]*(1.-alpha)+b[lines,1-axis]*alpha
        for sign in (-eps,eps):
            z = (coord+sign).astype(int)
            for k in (grid,grid-1):
                out[(z,k) if axis==0 else (k,z)] = True
    return out
