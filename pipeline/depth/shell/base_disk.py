"""Close the one attachment opening with a removable, inferred disk.

The observed vertices and triangles remain an exact prefix. Interior
rings use the harmonic extension of the boundary in arc-length coordinates.
A small round-over at the cut lets a detached casting have a lower face.
No image samples or surface measurements are inferred for the disk.
"""
import numpy as np
from .boundary import loop
from .surface import topology


def bridge(a,b,t,u):
    """Connect positively ordered concentric samples. Reverse the old rim."""
    rows=[]
    i=j=0
    while i<len(a) or j<len(b):
        v=a[i%len(a)]
        w=b[j%len(b)]
        if i<len(a) and (j==len(b) or t[i+1]+t[i]<=u[j+1]+u[j]):
            i+=1
            rows.append((a[i%len(a)],v,w))
        else:
            j+=1
            rows.append((v,w,b[j%len(b)]))
    return np.int32(rows)


def frequencies(count, attenuation):
    # The first mode must contract linearly. Higher modes normally contract
    # as r**k. In a concave loop the radial derivative at r=1 can then point
    # OUT of the disk. Interpolate toward a homothetic contraction, keeping
    # the boundary, first mode, centre and its limiting tangent fixed.
    if not 0. < attenuation <= 1.:
        raise ValueError("Invalid radial contraction")
    k = np.arange(count)
    if attenuation == 1.:
        return k
    return np.minimum(1, k) + attenuation * np.maximum(k - 1, 0)


def seal(v,t,span,*,pitch=.017,rounding=.018,attenuation=1.):
    if min(span,pitch)<=0. or rounding<0:
        raise ValueError('Invalid disk dimensions')
    rim=loop(t,len(v))
    raw=v[rim].astype(float)
    length=np.linalg.norm(raw-np.roll(raw,-1,0),axis=1)
    if np.min(length)<=0.:
        raise ValueError('Degenerate attachment edge')
    s=np.r_[0.,np.cumsum(length)]
    s/=s[-1]
    normal=np.cross(raw-raw.mean(0),np.roll(raw,-1,0)-raw.mean(0)).sum(0)
    if np.linalg.norm(normal)<1.e-10*span**2:
        raise ValueError('Degenerate disk')
    normal/=-np.linalg.norm(normal)
    rings=max(3,round(length.sum()/(2.*np.pi*pitch*span)))
    if rings>1024:
        raise ValueError('Excessive sampling')
    samples=max(128,4*len(raw))
    q=np.arange(samples)/samples
    pts=np.column_stack([np.interp(q,s,np.r_[row,row[0]]) for row in raw.T])
    coeff=np.fft.rfft(pts,axis=0)/samples
    rates=frequencies(len(coeff),attenuation)
    center=coeff[0].real.copy()
    result=[v]
    faces=[t]
    count=len(v)
    # Position and topology are independent of any camera convention.
    for layer in range(rings-1,0,-1):
        radius=layer/rings
        n=max(6,int(round(2.*np.pi*layer/2.))*2)
        u=np.linspace(0.,1.,n+1)
        k=min(len(coeff),n//2)
        spectrum=coeff[:k]*(radius**rates[:k])[:,None]
        xyz=np.fft.irfft(spectrum,n=n,axis=0)*n
        # A soft bevel whose maximum offset is in model units.
        xyz+=normal*(span*rounding*np.sqrt(1.-radius**8))
        ring=np.arange(count,count+n,dtype='i')
        result.append(xyz)
        faces.append(bridge(rim,ring,s,u))
        count+=n
        rim,s=ring,u
    result.append((center+normal*span*rounding)[None])
    faces.append(np.c_[np.roll(rim,-1),rim,np.full(len(rim),count,'i')])
    xyz,tri=np.vstack(result),np.int32(np.vstack(faces))
    info=topology(xyz,tri)
    if not info['closed'] or info['euler']!=2:
        raise ValueError('Nonmanifold disk '+str(info))
    return xyz,tri,dict(vertices=len(v),triangles=len(t),inferredFaces=len(tri)-len(t),
                        attachmentEdges=len(length),rings=rings,normal=normal.tolist())


def detach(v,t,record):
    n,m=record['vertices'],record['triangles']
    if (len(t)-m!=record['inferredFaces'] or not 0<m<len(t) or
        not 0<n<len(v) or t[:m].max()>=n or np.any(t[m:].max(1)<n) or
        len(loop(t[:m],n))!=record['attachmentEdges']):
        raise ValueError('Inconsistent disk metadata')
    return v[:n],t[:m]


