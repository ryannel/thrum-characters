"""Measure lower legs with a finite camera, using the existing full frames."""
from dataclasses import replace
import numpy as np
from h3_closure import (HOME,HERE,OUTPUT,Surface,read,read_mesh,read_build,field,surface,
                        normal_fit,outline,read_photo,digest,on_grid)
from h3_cameras import working_view
from h3_local_relief import bind
from h3_ground import gauge,registered,prepare,solve
from h3_wrist import trim, connect
from h3_clearance import clear
from h3_intersections import detect,sources
from h3_patch import publish
from h3_refine import split


def sensor_grid(series,n,amount):
    rows,depths=prepare(series)
    # Construct only training cameras. Do not select or align on check toes.
    cameras=[registered(r,rows[0],depths,amount) for r in rows[:n]]
    points,error=solve(rows[:n],cameras,n)
    return rows[:n],cameras,points,error


def sensors(series,record,n,amount,local=True,anchor=None):
    rows,cameras,points,error=sensor_grid(series,n,amount)
    files=read(HERE/'h3-turns.json')['files']
    inputs=[]
    offsets=[]
    for i,(r,cam) in enumerate(zip(rows,cameras,strict=True)):
        f=record['frames'][i]
        if f['name']!=r['name'] or not f['used']:
            raise ValueError("Check fitted exposure")
        # Cropped sensors remain attached to their own full-frame pixels.
        photo=read_photo(f['job'],files,record['span'],f['name'],factor=f['shape'][0]//1023)
        meta=series['stages'][i]['meta']
        photo=replace(photo,view=replace(photo.view,camera=cam),meta=meta)
        if anchor is not None:
            shift=gauge(photo,anchor)
            offsets.append(shift)
            photo=replace(photo,view=replace(photo.view,z=photo.view.z+shift['offset']))
        if local:
            photo=bind(photo)
        v=working_view(photo,series['options']['length'],mute=series['options']['mute'])
        # Keep the entire heel and forefoot. The top crop extends well
        # beyond the cut around the shin. Keep pixel centres unchanged.
        y=int(np.floor((r['joints'][13,1]+r['joints'][14,1])*.5-.275*cam.scale))
        if not 0<y<len(v.z):
            raise ValueError("No shin support")
        inputs.append(field.Exposure(v.name,cam.resample(1.,origin=(0,y)),v.foreground[y:],
                                      v.z[y:],v.normal[y:],v.valid[y:]))
    return inputs,points,error,offsets


def legs(views,step=.0035,*,levels=0,blur=.006):
    """Both feet are visible to the same cameras, including profile occlusion."""
    data,origin=field.field(views,step,.28,truncation=.16,slack=.04)
    x=origin[0]+step*np.arange(len(data))
    parts=[]
    log={}
    for side in (-1,1):
        clipped=data.copy()
        clipped[x*side<=0.]=step*3.
        v,t=surface.exterior(clipped,origin,step,blur=blur/step,close=1,pairs=0)
        if surface.topology(v,t)['euler']!=2:
            raise ValueError("Check holes in the initial foot volume")
        if v[:,1].min()>-.72 or v[:,1].max()<-.58:
            raise ValueError("A foot is incomplete")
        parts.append((v,t))
    del data
    v=np.vstack([q[0] for q in parts])
    t=np.vstack([parts[0][1],parts[1][1]+len(parts[0][0])])
    v=clear(v,t,surface.relax(v,t,pairs=3),tag='extract',log=log)
    # Do not score the artificial crop edge as a surface feature.
    def local(q):
        k=np.clip((-.53-v[:,1])/.08,0.,1.)
        return v+(q-v)*k[:,None]
    proposal=outline.fit_outline(v,t,views,.26,step,passes=4)
    v=clear(v,t,local(proposal),tag='outline',log=log)
    trial=normal_fit.refine(v.copy(),t,views,.26,step,steps=2)
    v=clear(v,t,local(trial),tag='normal',log=log)
    for j in range(levels):
        v,t=split(v,t,(v[:,1]<-.685)&(v[:,2]>-.095))
        # Midpoints on a previously planar triangle have no independent
        # curvature. Redistribute the new grid before accepting a starting
        # state, with both orientation and contact guards.
        w=np.clip((-.64-v[:,1])/.04,0.,1.)
        a=surface.redistribute(v,t,passes=3,shrink=.04)
        v=normal_fit.guarded_update(v,t,(a-v)*w[:,None])
        pairs,mask=detect(v,t)
        if pairs:
            loc=v[t[mask].ravel()]
            raise ValueError(f"{pairs} contacts before refining at {loc.min(0)} to {loc.max(0)}")
        step*=.5
        trial=normal_fit.refine(v.copy(),t,views,.16,step,steps=2,smooth=6,falloff=.05,bias=.045)
        w=np.clip((-.685-v[:,1])/.045,0.,1.)*np.clip((v[:,2]+.095)/.045,0.,1.)
        safe=normal_fit.guarded_update(v,t,(trial-v)*w[:,None])
        v=clear(v,t,safe,tag='detail'+str(j),log=log)
    return v.astype(float),t,log


def support(v):
    out=[]
    for s in (-1,1):
        points=v[(v[:,1]<-.69)&(s*v[:,0]>0.)]
        depth=points[:,2]
        lo,hi=np.percentile(depth,[2.,98.])
        heel=points[depth<lo+.2*(hi-lo)]
        toe=points[depth>hi-.2*(hi-lo)]
        floor=np.array([np.percentile(k[:,1],1.) for k in (heel,toe)])*1e3
        out.append(dict(heel=float(floor[0]),toe=float(floor[1]),slopeMm=float(floor[1]-floor[0]),
                        lengthMm=float(1e3*np.ptp(depth))))
    return out


def attach(model,v,t):
    """Cut two separate shin rings and reuse the head bridge at each seam."""
    from scipy.sparse.csgraph import connected_components
    count,labels=connected_components(surface.graph(t,len(v)),directed=False)
    if count!=2:
        raise ValueError("Expected two complete feet")
    xyz,faces=model.xyz,model.faces
    info=[]
    axes=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    for label in range(2):
        part=labels==label
        raw=t[part[t[:,0]]]
        ids,sub=np.unique(raw,return_inverse=True)
        leg=v[ids]
        middle=leg[np.abs(leg[:,1]+.58)<.01].mean(0)
        middle[1]=-.58
        source=(xyz-middle)@axes.T
        core=trim(source,faces,-.03,body=True,reach=.204)
        lower=trim((leg-middle)@axes.T,sub.reshape(-1,3).astype('i'),.03)
        joined,faces=connect(core,lower)
        xyz=(joined@axes+middle).astype('f').astype(float)
        info.append(dict(bodyRing=len(core[2]),legRing=len(lower[2])))
    if not surface.topology(xyz,faces)['closed']:
        raise ValueError("Shin seam failed")
    count,collided=detect(xyz,faces)
    if count:
        loc=xyz[faces[collided].ravel()]
        raise ValueError(f"Crossing in joined mesh × {count} at {loc.min(0)} to {loc.max(0)}")
    # Keep all previous inference labels by exact coordinate above the join.
    # connect() tapers over four ring pitches (12 mm) beyond the ends.
    old=model.xyz[:,1]>-.53
    current=xyz[:,1]>-.53
    if not np.array_equal(model.xyz[old],xyz[current]):
        raise ValueError("Moved the body")
    prior=np.zeros(len(xyz),'f')
    prior[current]=model.prior[old]
    prior[(xyz[:,1]<=-.53)&(xyz[:,1]>-.63)]=1.
    return Surface(xyz,faces,prior),info


def operation(series,model,record,amount=.75,levels=0,local=True,step=.0035,blur=.006,calibrate=False):
    n=record['closure']['index']
    inputs,points,error,offsets=sensors(series,record,n,amount,local,model if calibrate else None)
    v,t,steps=legs(inputs,step,levels=levels,blur=blur)
    before=support(model.xyz)
    after=support(v)
    print("Heel to toe in mm",np.round([r['slopeMm'] for r in before],1),
          np.round([r['slopeMm'] for r in after],1),flush=True)
    updated,rings=attach(model,v,t)
    return updated,dict(steps=steps,points=points.tolist(),residual=error.tolist(),
                        offsets=offsets,before=before,after=after,joins=rings)


def build(series,token,**cfg):
    code={n:digest(HERE/(n+'.py')) for n in ('h3_ground','h3_foot_fit','h3_clearance','h3_refine','h3_optics','h3_patch')}
    settings=dict(code=code,native=sources(),options=cfg)
    return publish(token,'shin','Local foot cameras',
                   "A finite camera fits the feet. The displayed comparison still uses the original body cameras. Shin joins are inferred.",
                   settings,lambda m,r:operation(series,m,r,**cfg))
