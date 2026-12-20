"""An analytic round-over for the inferred, detachable attachment disk."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from base import unit
from depth.shell.base_disk import bridge,loop,seal,detach
from depth.shell.surface import topology,normals
from depth.shell.normal_fit import scalar


def periodic(x,u,p):
    return np.column_stack([np.interp(u,x,np.r_[row,row[0]]) for row in p.T])


def harmonic(p,radius):
    coeff=np.fft.rfft(p,axis=0)
    return np.fft.irfft(coeff*(radius**np.arange(len(coeff)))[:,None],n=len(p),axis=0)


def rounded(v,t,span,*,radius=.022,spacing=.006,blur=.025,layers=8,pitch=.017):
    """Continue from the tangent of the body and turn to a smooth cap.

    A straight line to the first interior ring flips the vertex normals
    wherever the cut passes through a flared surface. Insert a circular
    arc in each boundary-normal plane, then use a harmonic extension of
    its inner rim. Every new vertex and triangle belongs to the disk.
    """
    if min(radius,spacing,blur,pitch,span)<=0 or layers<3:raise ValueError('Invalid closure dimensions')
    rim=loop(t,len(v))
    raw=v[rim].astype(float)
    lengths=np.linalg.norm(np.roll(raw,-1,0)-raw,axis=1)
    if np.min(lengths)<=0.:raise ValueError('Collapsed opening')
    s=np.r_[0.,np.cumsum(lengths)]
    length=s[-1]
    s/=length
    count=max(48,int(round(length/(spacing*span))))
    q=np.linspace(0.,1.,count+1)
    ring=periodic(s,q[:-1],raw)
    def low(a):
        return gaussian_filter1d(a,blur*span*count/length,axis=0,mode='wrap')
    arc=low(ring)
    tangent=unit(np.roll(arc,-1,0)-np.roll(arc,1,0))
    n=low(periodic(s,q[:-1],normals(v,t)[rim]))
    forward=unit(np.cross(tangent,n))
    outward=unit(np.cross(forward,tangent))
    radial=harmonic(arc,.978)-arc
    end=unit(np.cross(radial,tangent))
    angle=np.arctan2(scalar(end,forward),scalar(end,outward))
    angle=np.where(angle<-.5*np.pi,angle+2*np.pi,angle)
    angle=np.clip(low(angle),.32,np.pi)
    # The first short ring uses original arclength samples. Every
    # boundary edge keeps its two endpoints and the cut is reversible.
    res=[v]
    tri=[t]
    offset=len(v)
    u=s
    prev=rim
    for layer in range(1,layers+1):
        frac=layer/layers
        a=angle[:,None]*frac
        change=(np.sin(a)*forward+(np.cos(a)-1.)*outward)*(radius*span)
        base=ring+(arc-ring)*(frac*frac*(3.-2.*frac))
        if layer==1:
            xy=raw+periodic(q,s[:-1],change)
            w=s
        else:
            xy=base+change
            w=q
        new=np.arange(offset,offset+len(xy),dtype='i')
        tri.append(bridge(prev,new,u,w))
        res.append(xy)
        offset+=len(xy)
        u=w
        prev=new
    opened=np.vstack(res)
    skin=np.int32(np.vstack(tri))
    z,f,record=seal(opened,skin,span,pitch=pitch,rounding=0.)
    record.update(vertices=len(v),triangles=len(t),inferredFaces=len(f)-len(t),
                  attachmentEdges=len(rim),roundOverMm=radius*span,arcLayers=layers)
    return z,f,record

