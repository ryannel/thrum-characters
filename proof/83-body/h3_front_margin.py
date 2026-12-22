"""Extend slope constraints to the photographic contour of one hollow.

All trials share one range estimate, original measurements, tessellation
and camera. Only the source of the fine normals changes. Depth origin and
all colour come from the single full-body frame. The wider windows are for
evaluation only.
"""
import numpy as np
from scipy import ndimage

import h3_front_transfer as previous
import h3_photo_rim as contour
from h3_front_transfer import (extent, sample, full, local, fuse, rotated, turn_support,
                               sheet, split, Surface, rim_heights, unit, normals, integrate)
from h3_colour import exclude

WHOLE=()
THREE=previous.PARTS
FIVE=(*THREE,"foot0","foot1")


def taper(x):
    t=np.clip(x,0.,1.)
    return t*t*(3.-2.*t)


def grid_owners(mask,boxes):
    """Where boxes overlap, choose the more central one only across clear air.

    Each foot is in both windows in part. A line through the original
    subject would create a second seam. Require disjoint ownership on
    each 8-connected piece of the overlap.
    """
    if mask.ndim!=2 or mask.dtype!=bool or not 1<=len(boxes)<127:
        raise ValueError("Check window owners")
    limits={k:extent(box,mask.shape) for k,box in boxes.items()}
    owned=np.zeros(mask.shape,dtype=np.int8)
    for i,(name,box) in enumerate(boxes.items(),start=1):
        a,b,c,d=limits[name]
        inside=mask[c//2:d//2+1,a//2:b//2+1]
        labels,n=ndimage.label(inside,np.ones((3,3),bool))
        if not n:
            raise ValueError("Empty window")
        # A cropped piece of the other foot has no claim on this box.
        center=(.25*(a+b),.25*(c+d))
        yy,xx=np.nonzero(inside)
        nearest=np.argmin((xx+a//2-center[0])**2+(yy+c//2-center[1])**2)
        selected=labels==labels[yy[nearest],xx[nearest]]
        target=owned[c//2:d//2+1,a//2:b//2+1]
        if target[selected].any():
            raise ValueError("Overlapping parts need a continuous joint fit")
        target[selected]=i
    return limits,owned


def new_contour(view,mesh,target,rgb):
    """Move the supporting contour with its owner before fitting slopes."""
    rim,ij,_=contour.crossings(view,mesh)
    q=view.camera.project(mesh.xyz[:rim.stop])
    q[:,:2]=np.round(q[:,:2]*2)*.5
    x,y=ij.T
    q[rim,2]=target[y,x]
    rim_heights(q,view.foreground,target)
    xyz=mesh.xyz.copy()
    xyz[rim,2]=q[rim,2].astype("f")
    trial=Surface(xyz,mesh.faces,mesh.prior)
    return contour.trace(view,trial,rgb)


def tessellate(view,mesh,owners,limits):
    """Conforming refinement, same projected triangles for each candidate."""
    mask=view.foreground
    y,x=np.nonzero(mask)
    count=len(y)
    near=ndimage.distance_transform_edt(view.valid)[mask]
    active=np.zeros(len(mesh.xyz),bool)
    for i,(a,b,c,d) in enumerate(limits.values(),start=1):
        active[:count]|=(x*2>a)&(x*2<b)&(y*2>c)&(y*2<d)&(near>2.)&(owners[mask]==i)
    xyz,t=split(mesh.xyz,mesh.faces,active)
    xy=view.camera.project(xyz)[:,:2]*2.
    if np.max(np.abs(xy-np.rint(xy)))>.001:
        raise ValueError("Expected the original stamped lattice")
    return xyz,t,np.rint(xy).astype(int).T


def patch(view,initial,range4,base_n,frame_n,part,owned,grid,local_detail):
    """The correction tapers only at the rectangular edge of a window.

    On the outline fit all the way to the end of the surface. The rim
    inside the photo without a measured direction retains weak range
    weight. Record it separately. The split never grants new support.
    """
    a,b,c,d=local.BOXES[part]
    xlo,xhi,ylo,yhi=grid
    y,x=np.mgrid[ylo:yhi+1,xlo:xhi+1].astype("f")*.5
    h,w=view.z.shape
    u=((x+.5)*(full.SHAPE[0]/w)-a)*(768/(c-a))-.5
    j=((y+.5)*(full.SHAPE[1]/h)-b)*(1024/(d-b))-.5
    dist=np.minimum.reduce((u,j,767-u,1023-j))
    domain=sample(owned,x,y)>.999
    valid=domain&(sample(view.valid,x,y)>.999)
    before=sample(initial,x,y)
    base=unit(sample(base_n,x,y))
    dense=unit(sample(frame_n,(x+.5)*(frame_n.shape[1]/w)-.5,
                      (y+.5)*(frame_n.shape[0]/h)-.5))
    fade=domain*np.clip(dist/(768*.14),0.,1.)
    n=fuse(base,dense,fade)
    record=dict(observed=int(valid.sum()),unsupported=int((domain&~valid).sum()),local=local_detail)
    if local_detail:
        field,rotation=rotated(part)
        other=fuse(base,unit(sample(field,u,j)),fade)
        use=turn_support(dense) if part=="head" else np.ones_like(dist)
        n=unit(n+use[:,:,None]*(other-n))
        record.update(rotation=rotation,accepted=int((valid&(use>.5)).sum()))
    # Feet are at grazing incidence. Keep one quarter of the original
    # directions and a shorter screen length for both foot candidates.
    foot=part.startswith("foot")
    length,cap=(.018,.004) if foot else (.030,.005)
    if foot:
        n=unit(.75*n+.25*base)
    # Anchor regions of disagreement more strongly to the four-pass
    # range. No range from a cropped field enters this calculation.
    diff=sample(range4,x,y)-before
    risk=taper((np.abs(diff)-.005)/.008)*valid
    anchor=before+.25*risk*diff
    confidence=np.where(valid,1.,.1)+6.*risk
    after=integrate(anchor,n,domain,view.camera.scale*2,length,step=.060,confidence=confidence)
    edge=taper((dist-6)/(768*.12))*domain
    delta=edge*cap*np.tanh((after-before)/cap)
    record.update(grid=list(grid),lengthMm=length*1000,limitMm=cap*1000,
                  shiftMm=np.percentile(np.abs(delta[valid])*1000,[50,95,100]).round(5).tolist())
    return delta,domain,record


def refine(view,initial,start,range4,base_n,parts):
    if tuple(parts) not in (WHOLE,THREE,FIVE):
        raise ValueError("Check detail policy")
    limits,owner=grid_owners(view.foreground,{k:local.BOXES[k] for k in FIVE})
    xyz,t,(x,y)=tessellate(view,start,owner,limits)
    used=np.zeros(len(x),bool)
    details={}
    frame_n=normals(1536)
    for i,(part,grid) in enumerate(limits.items(),start=1):
        a,b,c,d=grid
        delta,domain,details[part]=patch(view,initial,range4,base_n,frame_n,part,
                                        (owner==i).astype("f"),grid,part in parts)
        idx=np.flatnonzero((x>=a)&(x<=b)&(y>=c)&(y<=d))
        at=(y[idx]-c,x[idx]-a)
        accepted=domain[at]
        use=idx[accepted]
        if used[use].any():
            raise ValueError("Double coverage")
        xyz[use,2]+=delta[at][accepted]
        used[use]=True
    mesh=Surface(xyz.astype('f').astype(float),t,np.zeros(len(xyz),'f'))
    target=initial.copy()
    target[view.foreground]=mesh.xyz[:int(view.foreground.sum()),2]
    result,details["contour"]=new_contour(view,mesh,target,contour.source())
    return result,target,details


def sculpt(photo,parts):
    v=photo.view
    z4,n0=previous.range_field(v)
    initial=previous.body(v,z4,n0)
    model,target,details=refine(v,initial,sheet(v,initial),z4,n0,parts)
    support=np.zeros(len(model.xyz),'f')
    support[:int(v.foreground.sum())]=(v.valid&~exclude(photo.rgb))[v.foreground]
    return model,support,target,details
