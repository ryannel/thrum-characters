"""Integrate measured tangent planes on the subdivided head. No normal texture."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from base import unit,normals,ramp,triangles
from conform import LID,mirror
from lip_rings import BOOTH
from raster import raster,sample
from multifit import depth_scale
from .project import normal_field,angular,visible
from .volume import dot
from .strain import limit


def integrate(body,surface,panels,span,*,strength=1.):
    """Solve a screened surface-gradient problem. Normals constrain neighbouring
    points; sparse calibrated depth removes drift. Keep the inside lining still."""
    ids=surface.ids
    S=surface.S
    v=surface.smooth(body)
    t=surface.tri
    W=surface.W
    n=normals(v,t)
    x,y,z=body[ids].T/span
    frontal=ramp(-.97,-.21,z)*ramp(1.05,.58,abs(x))*ramp(1.1,.65,y)
    # Forward motion on the face keeps landmark projection stable. Elsewhere
    # use a smooth approximation to the outer normal, not each crease normal.
    smooth=unit(W@(W@(W@normals(body[ids],surface.quad))))
    axis=unit(smooth*(1-frontal[:,None])+frontal[:,None]*[0,0,1.])
    locks=np.zeros(len(body))
    for side in BOOTH:
        locks[side[:3]]=1
    locks[np.r_[LID,mirror()[LID]]]=1
    boundary=np.zeros(len(ids))
    boundary[locks[ids]>0]=1.
    protection=boundary.copy()
    for _ in range(7):
        protection=np.maximum(boundary,.87*(W@protection))
    axis*=((1-protection)*ramp(-2.2,-1.69,y))[:,None]
    basis=[S.multiply(k[:,None].T).tocsr() for k in axis.T]
    i,j=np.unique(np.sort(np.stack([surface.f,np.roll(surface.f,1,1)],-1).reshape(-1,2),1),axis=0).T
    e=v[j]-v[i]
    length=np.linalg.norm(e,axis=1)
    a,b,c=v[t].transpose(1,0,2)
    area=np.bincount(t.ravel(),np.repeat(np.linalg.norm(np.cross(b-a,c-a),axis=1)/6,3),minlength=len(v))
    density=np.minimum(2.,(area[i]+area[j])*.5/np.maximum(length**2,.3))
    L=sparse.eye(len(ids))-W
    G=S[j]-S[i]
    stiffness=(G.T@sparse.diags(.25*density)@G+.63*L.T@L+
               S.T@sparse.diags(area*.005)@S+sparse.eye(len(ids))*.006).tocsr()
    A=stiffness.copy()
    b=np.zeros(len(ids))
    data={}
    def add(block,goal,weight):
        nonlocal A,b
        sub=block.multiply(weight[:,None])
        A+=sub.T@block
        b+=sub.T@goal
    tests=[]
    for name,o in panels.items():
        if o.normal is None:
            continue
        R=o.cam.R
        pos=o.cam.project(v)
        view=o.cam.normals(v,n)
        if getattr(o,'guided',False):
            # Integrating noisy slopes alone changes a silhouette that was
            # already measured. Linearise the same screen contour in the
            # subdivision basis, including its barycentric interpolation.
            from .bundle import weights
            from .project import outline
            xy,line,tri,bar,buf=outline(o,v,t)
            depth=buf[3]
            sx,sy=xy.T
            grad=o.cam.pull(line,o.gradient[sy,sx]*[1,-1]@R[:2])
            residual=(.72-o.sdf[sy,sx])/o.cam.scale
            stencil=sparse.csr_matrix((bar.ravel(),(np.arange(len(xy)).repeat(3),tri.ravel())),
                                      shape=(len(xy),len(v)))
            block=sum((stencil@d).multiply(g[:,None]) for d,g in zip(basis,grad.T))
            conf=weights(line,o.confidence,span)*ramp(-2.2,-1.7,line[:,1]/span)
            conf*=1. if name in ('front','left','right','rear') else .35
            add(block,np.clip(residual,-1.,1.),conf/(o.cam.scale*(1+(residual/2)**2)))
        else:
            _,_,depth=raster(pos,t,o.w,o.h)
        use=visible(pos,depth,o,view)&(v[:,1]>-125)
        if use.sum()<100:
            continue
        field=normal_field(o,pos,view,use)
        angles=angular(field,view)
        quality=use*ramp(.36,.88,view[:,2])*ramp(.14,.55,field[:,2])*ramp(76,24,angles)
        # The anterior neutral is landmark registered. Pitched and oblique
        # cameras have independent pose uncertainty.
        quality*=1. if name=='front' else (.7 if name in ('left','right','rear') else .31)
        quality*=1-(1-o.confidence)*ramp(-43,-65,v[:,1])*ramp(-82,-28,v[:,2])
        wt=np.minimum(quality[i],quality[j])*density
        good=np.flatnonzero(wt>.005)
        if not len(good):
            continue
        l,r=i[good],j[good]
        source=unit(o.cam.pull(v,field@R))
        observed=unit(source[l]+source[r])
        target=-dot(observed,e[good])
        block=sum((d[r]-d[l]).multiply(k[:,None]) for d,k in zip(basis,observed.T))
        slope=target/np.maximum(.4,length[good])
        add(block,target,wt[good]/(1+(slope/.64)**2))
        info=data[name]=dict(edges=len(good),beforeDeg=float(np.median(angles[use])))
        tests.append((info,source,use))
        if o.depth is not None:
            raw=sample(o.depth,pos[:,:2])
            scale,bias,conf=depth_scale(raw[use],pos[use,2])
            err=raw*scale+bias-pos[:,2]
            k=np.flatnonzero(quality>.05)
            axes=o.cam.pull(v,np.broadcast_to(R[2],v.shape))[k]
            add(sum(d[k].multiply(z[:,None]) for d,z in zip(basis,axes.T)),np.clip(err[k],-2,2),
                area[k]*quality[k]*conf*.003/(1+(err[k]/4)**2))
            info['depthConfidence']=float(conf)
    u=spsolve(A.tocsc(),b)
    cap=span*.053
    d=cap*np.tanh(u/cap)
    step,guard=limit(body[ids],triangles(surface.quad),axis*d[:,None],protection>=1.)
    result=body.copy()
    result[ids]+=strength*step
    norm=normals(surface.smooth(result),t)
    for info,target,use in tests:
        info['afterDeg']=float(np.median(angular(target[use],norm[use])))
    return result,dict(rmsMm=float(np.sqrt(np.mean(dot(S@step,S@step)))),views=data,strain=guard)
