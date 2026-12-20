"""Check whether two depth samples lie on one projected sheet.

Walk a scan segment from the near sample through projected triangle
adjacency. Part of a steep smooth sheet can move multiple depth samples
between two pixels without a change of front surface. Discard a transition
only on a complete monotone walk between the two detector centres.
"""
import numpy as np


def neighbors(t):
    """For each face, adjacent face across the edge *opposite* each vertex.

    The value -1 denotes a boundary and -2 a non-manifold edge.
    """
    t=np.asarray(t,dtype=np.int64)
    if t.ndim!=2 or t.shape[1]!=3 or t.size==0 or t.min()<0:
        raise ValueError('Expected indexed triangles')
    pairs=np.sort(t[:,[[1,2],[2,0],[0,1]]],axis=2).reshape(-1,2)
    if (pairs[:,1]==pairs[:,0]).any():
        raise ValueError('Invalid edge')
    code=pairs[:,0]*(t.max()+1)+pairs[:,1]
    order=np.argsort(code)
    table=code[order]
    start=np.r_[0,np.flatnonzero(table[1:]!=table[:-1])+1,len(table)]
    n=np.diff(start)
    start=start[:-1]
    result=np.full(len(order),-1,dtype=int)
    at=start[n==2]
    a,b=order[at],order[at+1]
    result[a],result[b]=b//3,a//3
    if np.any(n>2):
        result[order[np.repeat(n>2,n)]]=-2
    return result.reshape(t.shape)


def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def trace(xy,t,adjacent,p,q,start,end):
    """Return labels, number of crossed edges and last triangle on each path.

    'continuous' requires arrival at the actual far first-hit triangle.
    'turn' means the projected sheet folds back, 'open' an unmatched edge,
    'other' a different first hit at the end. Exact ties at a vertex,
    degenerate projections and non-manifold edges remain uncertain.
    """
    p,q=np.asarray(p,float),np.asarray(q,float)
    origin=np.asarray(start,int).copy()
    end=np.asarray(end,int)
    if (origin.shape!=end.shape or p.shape!=q.shape or p.shape!=(len(origin),2) or
        np.any(origin<0) or np.any(end<0)):
        raise ValueError('Expected occupied endpoint pairs')
    outcome=np.full(len(p),'ambiguous',dtype='<U10')
    alpha=np.zeros(len(p))
    count=np.zeros(len(p),int)
    run=np.arange(len(p))
    # Coerce to the same vertex coordinates given to the raster kernel.
    vertices=np.asarray(xy,np.float32)[:,:2].astype(float)
    tol=128*np.finfo(float).eps
    while len(run):
        now=origin[run]
        a=vertices[t[now]]
        u,v=a[:,[1,2,0]],a[:,[2,0,1]]
        area=cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
        sign=np.sign(area)
        direction=q[run]-p[run]
        initial=cross(v-u,p[run,None,:]-u)*sign[:,None]
        derivative=cross(v-u,direction[:,None,:])*sign[:,None]
        # At a fold we would immediately leave over the entering edge.
        at=initial+alpha[run,None]*derivative
        eps=tol*np.maximum(1.,np.max(np.abs(initial)+np.abs(derivative),axis=1))
        inside=(abs(area)>eps)&np.all(at>=-eps[:,None],axis=1)
        comes_back=inside&np.any((abs(at)<=eps[:,None])&(derivative<0.),axis=1)
        outcome[run[comes_back&(alpha[run]>0)]]='turn'
        exits=np.divide(-initial,derivative,out=np.full_like(initial,np.inf),where=derivative<0.)
        j=exits.argmin(1)
        leave=exits[np.arange(len(run)),j]
        reaches=inside&(leave>=1.-tol)
        matches=now==end[run]
        outcome[run[reaches&matches]]='continuous'
        outcome[run[reaches&~matches&(leave>1.+tol)]]='other'
        single=np.sum(exits<=leave[:,None]+tol,axis=1)==1
        through=inside&~reaches&~comes_back&single&(leave>alpha[run]+tol)
        next_face=adjacent[now,j]
        outcome[run[through&(next_face==-1)]]='open'
        keep=through&(next_face>=0)&(count[run]<len(t))
        run=run[keep]
        alpha[run]=leave[keep]
        count[run]+=1
        origin[run]=next_face[keep]
    return outcome,count,origin


def classify(projected,t,adjacent,h,y,x,axis,sign):
    p=np.column_stack([x,y])
    q=p+np.eye(2,dtype=int)[axis]*sign[:,None]
    return trace(projected,t,adjacent,p,q,h[y,x],h[q[:,1],q[:,0]])
