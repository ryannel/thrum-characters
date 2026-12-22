"""One screened rear range update on the unobserved, far side."""
from dataclasses import replace
import numpy as np
from scipy import ndimage as ndi
from h3_fair import Screen,retreat,normal_fit,surface
from h3_opening import ease


def rear_range(vertices,normals,image,*,grazing=.25):
    c=image.camera
    if c.R[2,2]>-.75:
        raise ValueError('Require a rear view')
    xy=c.project(vertices)
    coords=xy[:,[1,0]].T
    def sample(field):
        return ndi.map_coordinates(np.asarray(field,float),coords,order=1,mode='constant',cval=0.)
    mask=image.domain&image.valid
    inset=sample(ndi.distance_transform_edt(mask))/c.scale
    ok=sample(mask)
    z=sample(np.where(mask,image.z,0.))/np.maximum(ok,1.e-6)
    dz=(z-xy[:,2])/c.R[2,2]
    w=ease((normals@c.R[2]-grazing)/.45)*ease((inset-.003)/.011)
    w*=ease((.095-np.abs(dz))/.025)*ease((ok-.95)*20.)
    return dz,w


def advance(mesh,kept,views,image,*,radius=.012,scale=.043,limit=.065,bend=.002,
            taper=.035,hand=None,parts=6,gain=1.,strain=.0):
    v,t=mesh.xyz,mesh.faces
    fixed=np.zeros(len(v),bool)
    fixed[kept[0]]=1
    if hand is not None:
        fixed|=hand.weight(v)>.2
    screen=Screen(v,t,fixed,radius)
    ids=screen.ids
    guide=surface.normals(v,t)
    g=surface.average(screen.t,len(ids))
    n=guide[ids]
    for _ in range(5):n=g@n
    dz,w=rear_range(v[ids],n,image)
    obs=screen.free
    w=w[obs]
    data=np.c_[dz[obs]*w,w]
    filtered=screen.apply(data)
    desired=filtered[:,0]/np.maximum(filtered[:,1],.22)
    step=np.tanh(desired/limit)*limit
    # Constrain the slope as we approach a committed triangle.
    step=screen.apply(step[:,None])[:,0]
    if bend:
        step-=(bend/radius)**2*screen.lu.solve(screen.diff@v[ids,2])
    if taper or strain:
        from scipy.spatial import cKDTree
        dist=cKDTree(v[ids[~obs]]).query(v[ids[obs]],workers=3)[0]
        if taper:
            step*=ease(dist/taper)
        if strain:
            bound=np.maximum(strain*dist,1.e-6)
            step=screen.apply((bound*np.tanh(step/bound))[:,None])[:,0]
    trial=np.zeros((len(ids),3),'f')
    trial[obs,2]=step*(gain/parts)
    proposed=v.copy()
    for i in range(parts):
        proposed[ids]=normal_fit.guarded_update(proposed[ids],screen.t,trial)
    sensors=[(o.name,o.camera,o.z.shape) for o in views]
    changed,history=retreat(mesh,proposed,sensors,fixed,scale=scale)
    dist=np.linalg.norm(changed.xyz-mesh.xyz,axis=1)
    return changed,dict(moved=int(np.count_nonzero(dist)),retreat=history,
                        limitsMm=np.percentile(dist*1e3,[50,90,99,100]).tolist())
