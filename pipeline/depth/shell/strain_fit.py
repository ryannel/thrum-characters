"""Reconstruct relief subject to a bounded cost on local changes of shape.

Motion is a scalar per vertex times a slowly varying axis. Each triangle
fits the gradient of its displacement projected on the requested normal.
The stiffness term acts on the full displacement vector, including changes
in its axis across a fold.
"""
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from base import unit,ramp
from raster import sample
from ..registration import distance
from .surface import normals,average
from .condition import diffuse
from .normal_fit import scalar,observations
from .field_axis import field_axis


def project(v,t,axis,now,target,confidence,reach,stretch):
    """Build the surface FEM system without dividing by the viewing angle.

    Let K be the triangle's scalar stiffness matrix and N the desired
    face normal. With q_i = N · x_i and D_ii = N · axis_i, the cost is
    (q + D h)' K (q + D h). The second quadratic regularizes the change
    of every edge in 3D. A correct input is a fixed point irrespective
    of the mesh's curvature, boundary, resolution or polynomial order.
    """
    if reach<=0. or stretch<=0.:
        raise ValueError('Invalid stiffness or displacement scale')
    off=np.empty(t.shape,'f')
    diag=np.zeros(len(v),'f')
    mass=np.zeros(len(v),'f')
    load=np.zeros(len(v),'f')
    for start in range(0,len(t),64000):
        f=t[start:start+64000]
        a,b,c=f.T
        verts=v[a],v[b],v[c]
        area=np.cross(verts[1]-verts[0],verts[2]-verts[0])
        size=np.maximum(np.linalg.norm(area,axis=1),1.e-12*reach**2)
        up=area/size[:,None]
        # Rotate the face normal by the measured *change* at its vertices.
        # The interpolated normal and face normal usually differ, even on a
        # perfectly sampled input. Direct substitution biases sharp creases.
        old=unit(now[a]+now[b]+now[c])
        new=unit(target[a]+target[b]+target[c])
        spin=np.cross(old,new)
        first=np.cross(spin,up)
        second=np.cross(spin,first)
        cosine=scalar(old,new)
        goal=unit(up+first+second/np.maximum(1.+cosine,.1)[:,None])
        tilt=scalar(up,goal)
        quality=np.mean(confidence[f],axis=1)*ramp(-.3,.35,cosine)
        axes=axis[a],axis[b],axis[c]
        D=[scalar(u,goal) for u in axes]
        for k in range(3):
            i=(k+1)%3
            j=(k+2)%3
            w=.5*scalar(verts[i]-verts[k],verts[j]-verts[k])/size
            wi=w*quality
            # Remove the exactly flat component, avoiding cancellation
            # when the response is below the mesh's floating precision.
            q=scalar(verts[j]-verts[i],goal-tilt[:,None]*up)
            off[start:start+len(f),i]=-wi*D[i]*D[j]-w*stretch*scalar(axes[i],axes[j])
            np.add.at(diag,f[:,i],wi*D[i]**2+w*stretch)
            np.add.at(diag,f[:,j],wi*D[j]**2+w*stretch)
            np.add.at(load,f[:,i],wi*D[i]*q)
            np.add.at(load,f[:,j],-wi*D[j]*q)
            np.add.at(mass,f[:,k],size/(6.*reach**2))
    edge=sparse.coo_matrix((off.ravel(),(t.ravel(),np.roll(t,-1,axis=1).ravel())),
                           shape=(len(v),len(v))).tocsr()
    matrix=sparse.diags(diag+mass,format='csr')+edge+edge.T
    return matrix,load,mass


def recover(v,t,images,span,*,pitch=.0065,reach=.119,window=.24,power=10.,authority=4.,
            margin=.12,depth=.03,floor=.018,stretch=.18,steps=6,clip=.046,
            iterations=92,disagreement=1.,axis_mix=1.,gain_cap=1.,ray=0.,ray_power=12.,
            ray_steps=0,cardinal=0.,oblique_floor=.04,anchors=None,hold=1.,vertex=0.,pixels=False,detail=None,layers=None):
    if cardinal:
        # Keep every selected camera, but let each principal view determine
        # fine relief at broadside. Obliques constrain width independently
        # of this falloff. Pose is measured, not taken from image names.
        images=principal(images,cardinal,oblique_floor)
    v=np.float32(v)
    g=average(t,len(v))
    n=normals(v,t)
    axis=unit(diffuse(g,n,steps))
    broad=field_axis(v,t,span*window)
    if axis_mix!=1.:
        broad=unit(broad*axis_mix+axis*(1.-axis_mix))
    weight=np.zeros(len(v),'f')
    moment=np.zeros_like(n)
    point=np.zeros_like(weight)
    peak=np.zeros_like(weight)
    owner=np.full(len(v),-1,'i')
    if pixels:
        from .pixel_fit import observations as sampled
        sources=sampled(v,t,images,broad,n,pitch*span,span,power=power,margin=margin,layers=layers,**(detail or {}))
    else:
        sources=observations(v,t,images,broad,n,pitch*span,span,power=power,layers=layers)
    for k,ids,w,d,dz in sources:
        e=images[k]
        if k==0:w*=authority
        if margin>0. and not pixels:
            mask=e.domain
            ratio=min(1.,1./(span*pitch*e.camera.scale))
            shape=np.maximum(3,np.rint(np.array(mask.shape[::-1])*ratio)).astype(int)
            image=cv2.resize(np.float32(mask),tuple(shape),interpolation=cv2.INTER_AREA)
            sdf=distance(image>.5)
            coord=(e.camera.project(v[ids])[:,:2]+.5)*ratio-.5
            w*=ramp(.0,margin,sample(sdf,np.float32(coord))/(span*e.camera.scale*ratio))
        w*=ramp(-.48,.26,scalar(axis[ids],d))
        weight[ids]+=w
        moment[ids]+=w[:,None]*d
        point[ids]+=w*dz
        wins=w>peak[ids]
        owner[ids[wins]]=k
        peak[ids]=np.maximum(peak[ids],w)
    mass=np.maximum(1.e-12,weight)
    mean=moment/mass[:,None]
    conflict=np.maximum(0.,1.-scalar(mean,mean))
    confidence=weight/np.maximum(weight+floor,1.e-10)/(1.+disagreement*conflict)
    target=unit(n+(unit(moment)-n)*np.minimum(1.,gain_cap*confidence[:,None]))
    if ray:
        # Keep the horizontal and vertical positions of observed features
        # while changing height. Select a stable ray using only broad
        # incidence, never the rapidly changing directions of a wrinkle.
        view=motion_axis(v,images,broad,authority=authority,power=ray_power)
        if ray_steps:view=unit(diffuse(g,view,ray_steps))
        amount=ray*ramp(.02,.48,scalar(view,axis))
        axis=unit(axis+(view-axis)*amount[:,None])
    if not 0.<=vertex<=1.:
        raise ValueError('Invalid vertex energy fraction')
    system,rhs,diag=project(v,t,axis,n,target,confidence*(1.-vertex),reach*span,stretch)
    if vertex:
        from .normal_jacobian import assemble
        stiffness,force=assemble(v,t,axis,n,target,confidence*vertex)
        system=system+stiffness
        rhs+=force
        del stiffness,force
    limit=clip*span
    goal=rhs+diag*depth*confidence*np.clip(point/mass,-limit,limit)
    if anchors is not None:
        penalty,force=anchors.project(v,axis,diag*(reach*span)**2,hold)
        system=system+sparse.diags(penalty.astype('f'),format='csr')
        goal+=force
    pre=sparse.diags(1./np.maximum(1.e-10,system.diagonal()),format='csr')
    step,code=cg(system,goal,M=pre,rtol=.00065,maxiter=iterations)
    if code<0 or not np.isfinite(step).all():
        raise ValueError('Unstable projection')
    error=float(np.linalg.norm(system@step-goal)/(np.linalg.norm(goal)+1.e-12))
    h=limit*np.tanh(step/limit)
    report=dict(residual=error,converged=bool(code==0),owners={e.name:int((owner==i).sum()) for i,e in enumerate(images)},
                unobserved=int((owner<0).sum()),dominance=float(np.median(peak/mass)),
                disagreement=float(np.median(conflict[weight>floor])) if np.any(weight>floor) else None)
    return axis*h[:,None],report



def motion_axis(v,images,guide,*,authority,power):
    out=np.zeros_like(guide)
    for i,e in enumerate(images):
        cam=e.camera
        direction=np.broadcast_to(cam.R[2],v.shape)
        if getattr(cam,'inverse_distance',0.):
            direction=unit(cam.unproject(cam.project(v)+[0.,0.,1.])-v)
        w=np.maximum(0.,scalar(guide,direction))**power
        out+=direction*(w*(authority if i==0 else 1.)*e.gain)[:,None]
    return unit(out)


def principal(images,sharpness,floor):
    """Continuous alignment with the front, back, up, down and lateral axes."""
    from dataclasses import replace
    if not (sharpness>=0. and 0.<floor<=1.):
        raise ValueError('Invalid angular falloff')
    basis=images[0].camera.R
    out=[]
    for e in images:
        cosine=min(1.,np.max(np.abs(basis@e.camera.R[2])))
        # At a 45 degree bisector the two neighbouring broadside
        # measurements contribute first. Keep support in their gaps.
        weight=floor+(1.-floor)*cosine**sharpness
        out.append(replace(e,gain=e.gain*weight))
    return out
