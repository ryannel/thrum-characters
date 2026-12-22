"""Evaluate the original front's two normal windows at their own resolution.

Use a region defined by the visible big and little toe detections. Include
missing rays in angle agreement. The source of both fields is one exposure.
"""
import numpy as np
from h3_closure import (HOME, HERE, OUTPUT, read, read_build, read_mesh, digest, Surface,
                        surface, normal_fit, on_grid)
from h3_palm import Sensor, ease, patch, unit
from h3_patch import publish
from h3_clearance import clear
from h3_intersections import detect,sources
from depth.section import raster_camera, Portrait


def front(row):
    from h3_cameras import read_photo
    f=row['frames'][0]
    sensor=Sensor(f)
    photo=read_photo(f['job'],read(HERE/'h3-turns.json')['files'],row['span'],f['name'],
                     factor=f['shape'][0]//1023)
    sensor.mask=photo.view.foreground
    return sensor


def zone(sensor,side):
    if side not in (0,1):
        raise ValueError("Choose a visible foot")
    ids=np.array([15,16])+3*side
    if np.min(sensor.confidence[ids])<.45:
        raise ValueError("Unreliable toe positions")
    points=sensor.xy[ids]
    width=np.linalg.norm(points[1]-points[0])/sensor.camera.scale
    if not .038<width<.125:
        raise ValueError("Check toe spread")
    region=['_footA','_footB'][side]
    return region,points


def toes(sensor,cam,side):
    name,p=zone(sensor,side)
    field=sensor.field(name)
    cfg=(sensor.fields if name in sensor.fields else sensor.extra)[name]
    box=np.array(cfg['box'])
    scale=sensor.size/sensor.shape*cfg['size']/(box[2:]-box[:2])
    if not np.allclose(scale,scale[0]):
        raise ValueError("Check physical pixels")
    k=scale[0]
    a=np.floor((p.min(0)-np.array([.029,.026])*cam.scale+.5)*k).astype(int)
    b=np.ceil((p.max(0)+np.array([.029,.022])*cam.scale+.5)*k).astype(int)
    target=cam.resample(k,origin=a)
    y,x=np.mgrid[a[1]:b[1],a[0]:b[0]]
    q=(np.c_[x.ravel(),y.ravel()]+.5)/k-.5
    normal,w=field(q)
    # The window model also predicts the floor. Keep the independently
    # segmented full frame as the reference for which pixels are skin.
    u,v=np.rint(q).astype(int).T
    valid=(w>.94)&(normal[:,2]>.18)&sensor.mask[v,u]
    return target,x.shape,normal.reshape((*x.shape,3)),valid.reshape(x.shape)


def score(model,target):
    cam,shape,normal,valid=target
    t=model.faces[np.all(model.xyz[model.faces,1]<-.60,axis=1)]
    ids,t=np.unique(t,return_inverse=True)
    t=t.reshape(-1,3).astype('i')
    v=model.xyz[ids]
    hit,_,z=raster_camera(cam,cam.project(v),t,*shape[::-1])
    inside=hit>=0
    a,b,c=v[t.T]
    n=unit(np.cross(b-a,c-a))@cam.R.T
    result=n[hit]
    angle=np.degrees(np.arccos(np.clip(np.einsum('ijk,ijk->ij',result,normal),-1.,1.)))
    mask=inside&valid
    if mask.sum()<.5*valid.sum() or valid.sum()<100:
        raise ValueError("Insufficient overlap at toes")
    stats=dict(rays=int(valid.sum()),hit=float(mask.sum()/valid.sum()),median=float(np.median(angle[mask])),
               agree=float(((angle<25.)&mask).sum()/valid.sum()))
    return stats


def compare(tokens,cam):
    rows=[read_build(HOME,t) for t in tokens]
    s=front(rows[0])
    targets=[toes(s,cam,i) for i in range(2)]
    out={}
    for token,r in zip(tokens,rows,strict=True):
        if r['frames'][0]!=rows[0]['frames'][0]:
            raise ValueError("Different front frame")
        m=read_mesh(HOME,r)
        out[token]=[score(m,t) for t in targets]
        print(token[:8],np.round([[p['hit']*100,p['median'],p['agree']*100] for p in out[token]],2),flush=True)
    return out


def placement(sensor,cam,side,projected):
    """Align the toe end in screen space without changing its width or depth."""
    _,ends=zone(sensor,side)
    _,other=zone(sensor,1-side)
    split=np.mean([ends[:,0].mean(),other[:,0].mean()])
    def extent(mask):
        y,x=np.where(mask)
        keep=(y>ends[:,1].min()-.012*cam.scale)&((x-split)*(ends[:,0].mean()-split)>0)
        if keep.sum()<250:
            raise ValueError("Check forefoot support")
        left,right=np.percentile(x[keep],[1,99])
        return np.array([.5*(left+right),np.percentile(y[keep],99)])
    shift=extent(sensor.mask)-extent(projected)
    if np.linalg.norm(shift)>.015*cam.scale:
        raise ValueError("Not a local adjustment")
    return shift


def apply(model,row,camera,align=True,iterations=3,length=.011):
    from h3_palm import solve
    sensor=front(row)
    if not np.allclose(camera.R,np.eye(3)):
        raise ValueError("Require the original front axis")
    v=model.xyz.copy()
    t=model.faces
    info={}
    for side in range(2):
        tag,points=zone(sensor,side)
        hit,z=on_grid(camera,Surface(v,t,model.prior),sensor.mask.shape)
        shift=placement(sensor,camera,side,hit>=0) if align else np.zeros(2)
        q=camera.project(v)
        sign=np.sign(points[:,0].mean()-camera.offset[0])
        weight=ease((-.668-v[:,1])/.073)*ease((v[:,2]+.066)/.098)*(sign*v[:,0]>0)
        if weight.sum()<500:
            raise ValueError("Missing forefoot")
        ids,f=patch(t,weight)
        old=v[ids].astype('f')
        p=q[ids].copy()
        p[:,:2]+=shift*weight[ids,None]
        delta=camera.unproject(p)-old
        moved=normal_fit.guarded_update(old,f,(delta*(weight[ids,None]>0)).astype('f'))
        moved=clear(old,f,moved,tag='position')
        stats=dict(shift=shift.tolist())
        if iterations:
            xy=camera.project(moved)[:,:2]
            normal,confidence=sensor.field(tag)(xy)
            x,y=np.rint(xy).astype(int).T
            confidence*=sensor.mask[y,x]
            # In a pinhole view, up-facing surfaces can be as visible as
            # forward-facing ones. Use the actual central ray of this window.
            vec=camera.origin+camera.R[2]/camera.inverse_distance-moved[weight[ids]>.9].mean(0)
            vec/=np.linalg.norm(vec)
            right=np.cross([0.,1.,0.],vec)
            right/=np.linalg.norm(right)
            basis=np.stack([right,np.cross(vec,right),vec])
            source=(moved@basis.T).astype('f').astype(float)
            desired=normal@basis.T
            fade=weight[ids]
            updated,scores=solve(source,f,fade,(desired,confidence),(-desired,confidence*0.),
                                 mode='front',fair=3,length=length,iterations=iterations,protect='none')
            step=(updated-source)@basis
            proposed=normal_fit.guarded_update(moved,f,step.astype('f'))
            moved=clear(moved,f,proposed,tag='toe')
            stats['integrate']=scores
        if not np.array_equal(old[weight[ids]==0],moved[weight[ids]==0]):
            raise ValueError("Movement past the selected window")
        v[ids]=moved
        info[tag]=stats
    if detect(v,t)[0]:
        raise ValueError("Overlapping forefeet")
    return Surface(v,t,model.prior),info


def build(token,camera,**cfg):
    code={n:digest(HERE/(n+'.py')) for n in ('h3_forefoot','h3_ground','h3_palm','h3_patch','h3_clearance')}
    settings=dict(code=code,native=sources(),options=cfg,camera=camera.record())
    return publish(token,'toes','Front toe fields',
                   'The existing front windows guide toe surfaces. Hidden gaps and nails remain ambiguous.',
                   settings,lambda m,r:apply(m,r,camera,**cfg))
