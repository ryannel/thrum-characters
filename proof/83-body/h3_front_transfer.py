"""One front chart. Compare full-frame and same-photo directions on the same vertices.

Range scale comes from the full-frame pointmap. Neither the wider window nor
a later photograph supplies a single fitting sample. Keep the original camera,
mask and measurement domain intact. No image-space blur or texture normals.
"""
from dataclasses import replace
from functools import lru_cache

import cv2
import numpy as np
from scipy import ndimage

from h3_front_observe import calibrate, unit
from h3_front_resolution import original, register, resize
from h3_phase_audit import normals, pointmap, full, local
from h3_colour import exclude
from h3_refine import split
from depth.integration.screened import integrate
from sculpt.sequence import as_surface, complete, stamp
from sculpt.surface import Surface

PARTS=("head","hand0","hand1")
METHODS={
    "range":("Four passes","One full-frame range from four predictions per ray. Fit the original normals on the head solver’s grid."),
    "frame":("Full frame","Add 1,536-row full-frame normals on a denser head and both hands. No cropped predictions."),
    "windows":("Three crops","Use the head and both hand crops on that same grid. Inspect tiny dents at dark forehead spots."),
    "select":("Selective","Use the cropped face at strong turns supported by the full frame. Keep hand crops and check the jaw."),
}


def range_field(view):
    """Align the same-ray average once. Missing measurements remain unobserved."""
    raw=pointmap(1024)[:,:,2]
    (k,b),_=register(raw,original().view)
    depth=(resize(raw,view.z.shape).astype(float)*k+b).astype("f")
    filled,n=complete(replace(view,z=depth))
    return filled,n


def body(view,z,n):
    """Keep more range support near jumps. Edge confidence applies to fitting only."""
    reach=ndimage.distance_transform_edt(view.valid)
    low=ndimage.minimum_filter(np.where(view.valid,z,np.inf),size=7)
    high=ndimage.maximum_filter(np.where(view.valid,z,-np.inf),size=7)
    mixed=np.clip((high-low-.025)/.045,0.,1.)
    length=.022
    c=.1+.9*np.minimum(reach/8.,1.)+mixed*(length/.005)**2
    return integrate(z,n,view.foreground,view.camera.scale,length,
                     step=.05,passes=3,exponent=-1.,slope=.095,depth=.005,power=2.,
                     confidence=np.where(view.valid,c,.001))


def rim_heights(q,mask,z):
    """Extrapolate the last incident axial edge out to the half-pixel contour.

    A one-sample tip has no inward neighbour. Leave it at the tip height.
    This does not grant the contour any measured support.
    """
    rim=q[int(mask.sum()):]
    if not len(rim):
        return
    x_axis=rim[:,0]%1!=0
    if not np.all(x_axis!=(rim[:,1]%1!=0)):
        raise ValueError("Expected one axial crossing")
    xy=rim[:,:2]
    x,y=np.floor(xy).astype(int).T
    delta=np.column_stack([x_axis,~x_axis])*np.where(mask[y,x],1,-1)[:,None]
    u,v=(xy-.5*delta).astype(int).T
    a,b=(xy-1.5*delta).astype(int).T
    if not mask[v,u].all():
        raise ValueError("No crossing owner")
    inside=(a>=0)&(a<mask.shape[1])&(b>=0)&(b<mask.shape[0])
    rows=np.flatnonzero(inside)
    i=rows[mask[b[rows],a[rows]]]
    base=z[v[i],u[i]]
    rim[i,2]=base+.5*(base-z[b[i],a[i]])


def sheet(view,z):
    """Use the first head stamp with solved heights at the unmeasured fringe."""
    if z.shape!=view.valid.shape or not np.isfinite(z[view.foreground]).all():
        raise ValueError("Invalid fitted grid")
    chart=replace(view,valid=view.foreground,z=z)
    (q,faces,code),_=stamp(chart,rim=True)
    rim_heights(q,view.foreground,z)
    return as_surface(view.camera,(q,faces,code))


def extent(box,shape):
    """Inclusive limits on a half-pixel grid. Clip the solve to the image."""
    h,w=shape
    a,b,c,d=box
    if not (0<=a<c<=full.SHAPE[0] and 0<=b<d<=full.SHAPE[1]):
        raise ValueError("Invalid detail window")
    x0,y0,x1,y1=np.array(box)/np.tile(full.SHAPE,2)*np.tile((w,h),2)-.5
    return (2*max(0,int(np.floor(x0))),2*min(w-1,int(np.ceil(x1))),
            2*max(0,int(np.floor(y0))),2*min(h-1,int(np.ceil(y1))))


def sample(a,x,y):
    return cv2.remap(a.astype("f",copy=False),x,y,cv2.INTER_LINEAR)


@lru_cache(maxsize=3)
def rotated(part):
    _,box,reference,_,mask=next(row for row in full.windows() if row[0]==part)
    if tuple(box)!=local.BOXES[part]:
        raise ValueError("Mismatched sensor box")
    n=local.array(part,"base")
    matrix,stats=calibrate(reference,n,mask)
    return (n@matrix.T).astype("f"),stats["rotvecDeg"]


def turn_support(n,*,radius=3):
    """Look for a turn in either image axis before admitting fine face detail."""
    if n.ndim!=3 or n.shape[2]!=3 or radius<1:
        raise ValueError("Expected a grid of directions")
    # Repeat the outer samples only to avoid wrapping between window margins.
    p=np.pad(n,((radius,radius),(radius,radius),(0,0)),mode="edge")
    r=radius
    dx=p[r:-r,2*r:]-p[r:-r,:-2*r]
    dy=p[2*r:,r:-r]-p[:-2*r,r:-r]
    change=np.degrees(np.sqrt(np.sum(dx*dx+dy*dy,axis=2)))
    # This maximum selects which field to trust. No value is copied to
    # a neighbouring pixel of either the range or the normal field.
    support=np.clip((ndimage.maximum_filter(change,9)-6.)/6.,0.,1.)
    return support*support*(3.-2.*support)


def fuse(base,other,fade):
    agreement=np.einsum("ijk,ijk->ij",base,other)
    angle=np.degrees(np.arccos(agreement.clip(-1,1)))
    trust=fade*(other[:,:,2]>.055)*np.clip((38-angle)/20.,0.,1.)
    return unit(base+trust[:,:,None]*(other-base))


def patch(view,z,part,method,box,grid,frame_n):
    """Fit on the same half-pixel lattice as the subdivided head mesh."""
    a,b,c,d=box
    xlo,xhi,ylo,yhi=grid
    y,x=np.mgrid[ylo:yhi+1,xlo:xhi+1].astype("f")*.5
    h,w=view.z.shape
    u=((x+.5)*(full.SHAPE[0]/w)-a)*(768/(c-a))-.5
    j=((y+.5)*(full.SHAPE[1]/h)-b)*(1024/(d-b))-.5
    dist=np.minimum.reduce((u,j,767-u,1023-j))
    valid=sample(view.valid,x,y)>.999
    before=sample(z,x,y)
    base=unit(sample(view.normal,x,y))
    dense=unit(sample(frame_n,(x+.5)*(frame_n.shape[1]/w)-.5,
                      (y+.5)*(frame_n.shape[0]/h)-.5))
    fade=valid*np.clip(dist/(768*.14),0.,1.)
    n=fuse(base,dense,fade)
    record={}
    if method in ("windows","select"):
        local_n,rotation=rotated(part)
        other=fuse(base,unit(sample(local_n,u,j)),fade)
        use=turn_support(dense) if method=="select" and part=="head" else np.ones_like(dist)
        n=unit(n+use[:,:,None]*(other-n))
        record.update(rotation=rotation,accepted=int((valid&(use>.5)).sum()))
    elif method!="frame":
        raise ValueError("Unknown sampling method")
    after=integrate(before,n,valid,view.camera.scale*2,.012,step=.060)
    # The taper only controls the displacement at crop borders and near
    # gaps in the original sample grid. Never move a silhouette vertex.
    reach=ndimage.distance_transform_edt(valid)
    edge=np.clip((reach-4)/9,0.,1.)*np.clip((dist-6)/(768*.12),0.,1.)
    edge=edge*edge*(3-2*edge)
    delta=edge*.003*np.tanh((after-before)/.003)
    record.update(grid=list(grid),valid=int(valid.sum()),
                  shiftMm=np.percentile(np.abs(delta[valid])*1000,[50,95,100]).round(5).tolist())
    return delta,edge,record


def refine(view,z,m,method):
    """A conforming split with a common vertex budget for all three tests."""
    count=int(view.foreground.sum())
    regions={k:extent(local.BOXES[k],view.z.shape) for k in PARTS}
    active=np.zeros(len(m.xyz),bool)
    near=ndimage.distance_transform_edt(view.valid)[view.foreground]
    y,x=np.where(view.foreground)
    for a,b,c,d in regions.values():
        active[:count]|=(x*2>a)&(x*2<b)&(y*2>c)&(y*2<d)&(near>2.)
    xyz,t=split(m.xyz,m.faces,active)
    xy=view.camera.project(xyz)[:,:2]*2.
    if np.max(np.abs(xy-np.rint(xy)))>.001:
        raise ValueError("The half-pixel lattice changed")
    x,y=np.rint(xy).astype(int).T
    dz=np.zeros(len(x))
    taken=np.zeros(len(x))
    details={}
    frame_n=normals(1536)
    for part,grid in regions.items():
        a,b,c,d=grid
        delta,weight,details[part]=patch(view,z,part,method,local.BOXES[part],grid,frame_n)
        idx=np.flatnonzero((x>=a)&(x<=b)&(y>=c)&(y<=d))
        at=(y[idx]-c,x[idx]-a)
        accepted=weight[at]>taken[idx]
        dz[idx[accepted]]=delta[at][accepted]
        taken[idx[accepted]]=weight[at][accepted]
    xyz[:,2]+=dz
    result=Surface(xyz.astype('f').astype(float),t,np.zeros(len(xyz),'f'))
    target=z.copy()
    target[view.foreground]=result.xyz[:count,2]
    return result,target,details


def sculpt(photo,method):
    if method not in METHODS:
        raise ValueError("Unknown front recipe")
    view=photo.view
    z,n=range_field(view)
    fit=body(view,z,n)
    model=sheet(view,fit)
    details={}
    if method!="range":
        model,fit,details=refine(view,fit,model,method)
    support=np.zeros(len(model.xyz),'f')
    support[:int(view.foreground.sum())]=(view.valid&~exclude(photo.rgb))[view.foreground]
    return model,fit,support,details
