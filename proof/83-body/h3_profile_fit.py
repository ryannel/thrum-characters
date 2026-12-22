"""Use the incoming native profile sensor before locking its visible surface."""
import numpy as np
from h3_closure import Surface, on_grid, surface
from h3_opening import ease,split
from h3_palm import Sensor,solve,patch
from h3_advance import retreat
from h3_transverse import detect


def weight(xyz,sensor):
    index=3 if sensor.camera.R[2,0]>0 else 4
    if sensor.confidence[index]<.5:
        raise ValueError('Check the visible ear landmark')
    xy=sensor.camera.project(xyz)
    a,b=((xy[:,:2]-sensor.xy[index])/sensor.camera.scale).T
    return ease((.094-np.abs(a))/.048)*ease((.121-np.abs(b))/.054)


def divide(model,locked,sensor,levels):
    v,t,prior=model.xyz,model.faces,model.prior
    stop=len(locked[1])
    for level in range(levels):
        active=(weight(v,sensor)>.05)&(v[:,0]*sensor.camera.R[2,0]>.038)
        active[locked[0]]=0
        # Avoid making the already densely sampled front any finer.
        lengths=np.linalg.norm(v[t[:,0]]-v[t[:,1]],axis=1)
        nearby=np.bincount(t[lengths>.0018].ravel(),minlength=len(v))
        active&=nearby>0
        if not active.any():break
        v,t=split(v,t,active)
        v=v.astype('f').astype(float)
        prior=np.r_[prior,np.zeros(len(v)-len(prior),'f')]
        if not np.array_equal(t[:stop],model.faces[:stop]):
            raise ValueError('A prior triangle was split')
    if levels and detect(v,t)[0]:
        raise ValueError('Contact after subdividing the head')
    return Surface(v,t,prior)


def fit(model,locked,prefix,frame,*,levels=1,length=.013,fair=5,iterations=3,inward=0.,scale=.009):
    sensor=Sensor(frame)
    c=sensor.camera
    if abs(c.R[2,0])<.75:
        raise ValueError('Need a near-profile head sensor')
    m=divide(model,locked,sensor,levels)
    fixed=np.zeros(len(m.xyz),bool)
    fixed[locked[0]]=1
    w=weight(m.xyz,sensor)
    w[fixed]=0.
    ids,t=patch(m.faces,w)
    hit,z=on_grid(c,m,frame['shape'])
    xy=c.project(m.xyz[ids])
    u,v=np.rint(xy[:,:2]).astype(int).T
    inside=(u>=0)&(u<hit.shape[1])&(v>=0)&(v<hit.shape[0])
    if not inside.all():raise ValueError('Cropped ear')
    visible=(hit[v,u]>=0)*ease(1.3-(z[v,u]-xy[:,2])/.006)
    # The head integrator audits its own float32 boundary. Rotate a working
    # copy and transfer only the depth difference into the untouched model.
    p=(m.xyz[ids]@c.R.T).astype('f').astype(float)
    normal,confidence=sensor.field('_head')(xy[:,:2])
    fade=w[ids]*visible
    g=surface.average(t,len(ids))
    for _ in range(5):fade=np.minimum(fade,g@fade)
    updated,result=solve(p,t,fade,(normal,confidence),(-normal,confidence*0.),
                         mode='front',fair=fair,iterations=iterations,length=length)
    step=(updated-p)[:,2]-inward*fade
    target=m.xyz.copy()
    target[ids]+=step[:,None]*c.R[2]
    cameras=[(v.name,v.camera,v.z.shape) for v in prefix]
    actual,history=retreat(m,target,cameras,fixed,scale=scale)
    return actual,dict(vertices=len(ids),refined=len(actual.xyz)-len(model.xyz),
                       proposed=result,retreat=history,moved=int(np.sum(np.any(actual.xyz!=m.xyz,axis=1))))
