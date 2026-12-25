"""Temporary export-only neck adaptor. The two Blender studies remain independent.

Trim on existing edges, connect simple boundary loops in preserved order and
fair three rows. The very same sparse map transports every posed sample.
"""
import numpy as np
from scipy import sparse


def boundary(t):
    edges=np.column_stack([t.ravel(),np.roll(t,-1,1).ravel()])
    _,ix,count=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True,return_index=True)
    if count.max()>2:
        raise ValueError('Non-manifold edge')
    return edges[ix[count==1]]


def ring(v,t,forward):
    edges=boundary(t)
    successor=dict(edges if forward else edges[:,::-1])
    if not len(edges) or len(successor)!=len(edges):raise ValueError('Branched neck')
    points=v[edges[:,0]]
    start=edges[np.argmax(points[:,1]-2*abs(points[:,0])),0]
    seq=[start]
    while successor[seq[-1]]!=start:
        seq.append(successor[seq[-1]])
        if len(seq)>len(edges):raise ValueError('Loop failure')
    if len(seq)!=len(edges):raise ValueError('Multiple boundary components')
    seq=np.array(seq+[start])
    delta=np.diff(v[seq],axis=0)
    if np.sum(v[seq[:-1],0]*delta[:,1])<=0:
        raise ValueError('Reversed seam')
    length=np.r_[0.,np.cumsum(np.linalg.norm(delta,axis=1))]
    return seq,length/length[-1]


def resample(path,u,n):
    seq,f=path
    i=np.searchsorted(f,u,side="right")-1
    w=(u-f[i])/(f[i+1]-f[i])
    return sparse.csr_matrix((np.r_[1-w,w],(np.tile(np.arange(len(u)),2),np.r_[seq[i],seq[i+1]])),
                             shape=(len(u),n))


def strip(bottom,top,z0,z1):
    """Advance the lower or upper boundary using the shorter new diagonal."""
    a,u=bottom
    b,v=top
    i=j=0
    face=[]
    uv=[]
    while i<len(a)-1 or j<len(b)-1:
        if j==len(b)-1 or (i<len(a)-1 and abs(u[i+1]-v[j])<abs(v[j+1]-u[i])):
            face.append([a[i],a[i+1],b[j]])
            uv.append([[u[i],z0],[u[i+1],z0],[v[j],z1]])
            i+=1
        else:
            face.append([a[i],b[j+1],b[j]])
            uv.append([[u[i],z0],[v[j+1],z1],[v[j],z1]])
            j+=1
    return np.array(face),np.asarray(uv)*[.98,.089]+[.01,.51]


def adapter(b,bt,bu,h,ht,hu,origin):
    """Inputs in Blender metres. Return a convex stencil and frozen triangle groups."""
    take_b=bt[b[bt,2].mean(1)<1.388]
    mask_b=b[bt,2].mean(1)<1.388
    mask_h=h[ht,2].mean(1)>-.121
    take_h=ht[mask_h]
    ids_b,tb=np.unique(take_b,return_inverse=True)
    ids_h,th=np.unique(take_h,return_inverse=True)
    tb=tb.reshape(-1,3)
    th=th.reshape(-1,3)+len(ids_b)
    v=np.r_[b[ids_b],h[ids_h]+origin]
    bottom=ring(v,tb,False)
    top=ring(v,th,True)
    n=len(v)
    u=np.arange(64)/64
    U=resample(bottom,u,n)
    V=resample(top,u,n)
    seq=[bottom]
    blend=[sparse.eye(n,format='csr')]
    for j in (1,2,3):
        indices=n+(j-1)*len(u)+np.arange(len(u))
        seq.append((np.r_[indices,indices[0]],np.r_[u,1.]))
        blend.append(U*(1-j/4)+V*(j/4))
    seq.append(top)
    # Both original atlases and the independent bridge sit in one UV tile.
    tri=[tb,th]
    uv=[bu[mask_b]*.48+.01,hu[mask_h]*.48+[.51,.01]]
    for j,(bot,cap) in enumerate(zip(seq[:-1],seq[1:])):
        q,s=strip(bot,cap,j/4,(j+1)/4)
        tri.append(q)
        uv.append(s)
    t=np.concatenate(tri)
    op=sparse.vstack(blend,format='csr')
    if len(boundary(t)):raise ValueError('Adapter did not close the skin')
    links=sparse.csr_matrix((np.ones(t.size),(t.ravel(),np.roll(t,-1,axis=1).ravel())),shape=(op.shape[0],)*2)
    if (links!=links.T).nnz:raise ValueError('Winding mismatch')
    avg=sparse.diags(1./np.asarray(links.sum(1)).ravel())@links
    w=np.zeros(op.shape[0])
    w[n:]=.78
    w[bottom[0]]=w[top[0]]=.64
    for _ in range(2):
        w=np.maximum(w,(links@w>0)*.15)
    smooth=sparse.diags(1-w)+sparse.diags(w)@avg
    for _ in range(5):op=smooth@op
    if not np.allclose(op.sum(1),1) or op.data.min()<0:
        raise ValueError('Non-convex interpolation')
    joined=op@v
    a,b0,c=joined[t].transpose(1,0,2)
    volume=(a*np.cross(b0,c)).sum()/6
    if volume<=0:raise ValueError('Reversed mesh')
    meta=dict(cut_body_m=1.388,cut_head_m=-.121,bottom=len(bottom[0])-1,top=len(top[0])-1,
              rows=3,new_vertices=192,new_triangles=len(t)-len(tb)-len(th),volume_m3=volume,
              vertex_count=len(joined),triangles=len(t),euler=len(joined)-len(t)//2)
    return dict(v=joined,t=t.astype(np.int32),uv=np.concatenate(uv),op=op,from_body=ids_b,from_head=ids_h,
                body_tri=np.flatnonzero(mask_b),head_tri=np.flatnonzero(mask_h),meta=meta)

