"""Integrate measured normal directions on the movable part of a body."""
import numpy as np
from h3_fair import Screen, normal_fit, surface, retreat
from h3_opening import ease
from sculpt.surface import unit


def normal_step(xyz,t,image,screen,*,power=3.,bias=.12,slope=.85,fair=.002,
                direction='front',scale=.38,bound=.009):
    """Reuse the head observation weights, visibility and element loads."""
    ids=screen.ids
    current=surface.normals(xyz,t)
    guide=current.copy()
    smooth=guide[ids]
    graph=surface.average(screen.t,len(ids))
    for _ in range(8):
        smooth=graph@smooth
    guide[ids]=unit(smooth)
    observed,weight,dz,_,_=normal_fit.collect(xyz,t,[image],guide,current,.0025,scale,power=power)
    n=guide[ids]
    agreement=np.einsum('ij,ij->i',observed[ids],n)
    confidence=weight[ids]/(weight[ids]+.052)*ease((agreement+.20)/.55)
    goal=unit(n+(slope*confidence)[:,None]*(observed[ids]-n))
    _,rhs,_=normal_fit.elements(xyz[ids],screen.t,n,goal,screen.radius)
    active=screen.free
    load=rhs[active]+bias*np.clip(dz[ids][active],-.036,.036)*confidence[active]*screen.mass
    shift=screen.lu.solve(load)
    step=n[active]*(bound*np.tanh(shift/bound))[:,None]
    if fair:
        step-=(fair/screen.radius)**2*screen.lu.solve(screen.diff@xyz[ids])
    if direction=='front':
        step[:,:2]=0.
    elif direction!='surface':
        raise ValueError('Unknown displacement basis')
    return step


def advance(mesh,kept,views,image,*,steps=3,length=.017,scale=.033,hand=None,**cfg):
    v=mesh.xyz.astype('f')
    t=mesh.faces
    fixed=np.zeros(len(v),bool)
    fixed[kept[0]]=1
    if hand is not None:
        fixed|=hand.weight(v)>.2
    if fixed.all():
        return mesh,dict(moved=0)
    screen=Screen(v,t,fixed,length)
    ids=screen.ids
    shift=np.zeros((len(ids),3),'f')
    for _ in range(steps):
        shift[screen.free]=normal_step(v,t,image,screen,**cfg)
        v[ids]=normal_fit.guarded_update(v[ids],screen.t,shift)
    sensors=[(o.name,o.camera,o.z.shape) for o in views]
    changed,history=retreat(mesh,v.astype(float),sensors,fixed,scale=scale)
    dist=np.linalg.norm(changed.xyz-mesh.xyz,axis=1)
    return changed,dict(moved=int(np.count_nonzero(dist)),retreat=history,
                        limitsMm=np.percentile(dist*1e3,[50,90,99,100]).tolist())
