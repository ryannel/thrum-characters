"""Test stronger crease transfer on one photo without relaxing the reference check."""
import numpy as np
from scipy import ndimage

from h3_front_transfer import (full, local, normals, sample, turn_support, fuse, integrate,
                               rotated, split, unit, Surface)
from h3_front_margin import taper
from raster import raster


def limit_angle(base,measured,limit):
    """Clamp the excursion on the unit sphere instead of erasing a strong turn."""
    if not (0<limit<=180 and base.shape==measured.shape and base.shape[-1]==3):
        raise ValueError("Check direction limit")
    dot=np.sum(base*measured,axis=-1,keepdims=True)
    tangent=measured-dot*base
    length=np.linalg.norm(tangent,axis=-1,keepdims=True)
    angle=np.arctan2(length,dot)
    clipped=np.minimum(angle,np.radians(limit))
    axis=unit(tangent)
    return unit(np.where(length>1.e-6,base*np.cos(clipped)+axis*np.sin(clipped),base)).astype("f")


def margin(domain,factor):
    if domain.ndim!=2 or domain.dtype!=bool or factor not in (2,4):
        raise ValueError("Expected a patch or its subdivision")
    inside=ndimage.distance_transform_edt(np.pad(domain,1))[1:-1,1:-1]
    return taper((inside/factor-6.)/12.)


def patch(view,mesh,factor):
    """The middle half of the head window, inset from the silhouette."""
    a,b,c,d=local.BOXES["head"]
    native=np.array([a+.25*(c-a),b+.2*(d-b),a+.75*(c-a),b+.72*(d-b)])
    xy=native/np.tile(full.SHAPE,2)*np.tile(view.z.shape[::-1],2)
    left,top,right,bottom=np.floor(factor*xy).astype(int)
    y,x=np.mgrid[top:bottom+1,left:right+1].astype("f")/factor
    h,w=view.z.shape
    u=((x+.5)*(full.SHAPE[0]/w)-a)*768/(c-a)-.5
    j=((y+.5)*(full.SHAPE[1]/h)-b)*1024/(d-b)-.5
    projected=view.camera.project(mesh.xyz)
    projected[:,:2]=projected[:,:2]*factor-[left,top]
    hit,_,z=raster(projected,mesh.faces,*x.shape[::-1])
    domain=(hit>=0)&(sample(view.valid,x,y)>.999)
    raw=unit(sample(view.normal,x,y))
    frame=normals(1536)
    dense=unit(sample(frame,(x+.5)*(frame.shape[1]/w)-.5,(y+.5)*(frame.shape[0]/h)-.5))
    drive=fuse(raw,dense,domain)
    field,_=rotated("head")
    target=unit(sample(field,u,j))
    # Trust a rapid change only where the full frame sees one too.
    strength=turn_support(dense,radius=3*factor//2)*taper((target[:,:,2]-.1)/.23)
    return dict(z=z,domain=domain,scale=view.camera.scale*factor,offset=[int(left),int(top)],
                target=target,raw=raw,drive=drive,strength=strength,dense=dense)


def displacement(p,factor,limit,length,*,cap=.002):
    """Keep broad shape from the incoming surface. Zero freedom at the patch edges."""
    target=p["target"]
    if limit is None:
        local_n=fuse(p["raw"],target,p["domain"])
    else:
        local_n=limit_angle(p["raw"],target,limit)
    goal=unit(p["drive"]+p["strength"][:,:,None]*(local_n-p["drive"]))
    valid=p["domain"]&(goal[:,:,2]>.01)
    z=p["z"]
    fitted=integrate(z,goal,valid,p["scale"],length,step=.03)
    edge=margin(valid,factor)
    return edge*cap*np.tanh((fitted-z)/cap)


def indices(view,xyz,offset,factor,shape):
    projected=view.camera.project(xyz)[:,:2]*factor-offset
    ids=np.flatnonzero(((projected>=0)&(projected<shape[::-1])).all(axis=1))
    i,j=np.rint(projected[ids]).astype(int).T
    good=(i<shape[1])&(j<shape[0])
    return ids[good],j[good],i[good]


def refine(view,mesh,support,*,factor=4,limit=20.,length=.005):
    """Conforming refinement of the actual open surface. No new measured support."""
    data=patch(view,mesh,factor)
    dz=displacement(data,factor,limit,length)
    xyz,t=mesh.xyz,mesh.faces
    def select(pos):
        return indices(view,pos,data["offset"],factor,dz.shape)
    ids,j,i=select(xyz)
    if factor==4:
        active=np.zeros(len(xyz),bool)
        active[ids]=margin(data["domain"],factor)[j,i]>0
        xyz,t=split(xyz,t,active)
        ids,j,i=select(xyz)
    elif factor!=2:
        raise ValueError("Choose the incoming spacing or half of it")
    xyz=xyz.copy()
    move=dz[j,i]
    adjust=abs(move)>0.
    positions=view.camera.project(xyz[ids[adjust]])[:,:2]*factor-data["offset"]
    if not np.allclose(positions,np.column_stack([i[adjust],j[adjust]]),atol=.001,rtol=0.):
        raise ValueError("Detail left the common lattice")
    xyz[ids,2]+=move
    trial=Surface(xyz.astype("f").astype(float),t,np.zeros(len(xyz),"f"))
    extra=np.zeros(len(trial.xyz)-len(support),"f")
    heights=np.zeros(view.valid.shape,"f")
    heights[view.foreground]=trial.xyz[:int(view.foreground.sum()),2]
    delta=np.abs(trial.xyz[:len(mesh.xyz),2]-mesh.xyz[:,2])
    return trial,np.r_[support,extra],heights,dict(factor=factor,limit=limit,length=length,
        offset=data["offset"],shape=list(dz.shape),additional=len(extra),
        adjusted=int(adjust.sum()),shiftMm=np.percentile(delta[delta>0]*1.e3,[50,95,100]).round(6).tolist())
