"""Cross-camera adjustment using only source rays and their silhouettes.

Each observation gets one rigid pose, scale and offset. No corrections can
vary by image location. The first sensor defines the world frame. This fit
never takes a mesh, a rendered mask, or per-candidate registration as input.
"""
from dataclasses import replace
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from ..registration import distance
from .normal_fit import at_scale, scalar


def camera_at(base, par, pivot, span):
    """Pose around a shared world pivot to decouple translation and yaw."""
    r=Rotation.from_rotvec(par[:3]).as_matrix()@base.R
    scale=base.scale*np.exp(par[3])
    pos=base.project(pivot)+span*par[4:]*[base.scale,base.scale,1.]
    center=getattr(base,"center",np.zeros(2))
    q=r@pivot
    screen=scale*q[:2]*[1.,-getattr(base,"aspect",1.)]
    uv=center+(pos[:2]-center)*(1.-getattr(base,"inverse_distance",0.)*q[2])
    return replace(base,R=r,scale=scale,offset=np.r_[uv-screen,pos[2]-q[2]])


def derivative(grid, xy):
    """Bilinear samples and their derivatives on the same pixel convention."""
    h,w,_=grid.shape
    x,y=xy.T
    i,j=x.astype(int).clip(0,w-2),y.astype(int).clip(0,h-2)
    u,v=(x-i).clip(0,1)[:,None],(y-j).clip(0,1)[:,None]
    a,b,c,d=grid[j,i],grid[j,i+1],grid[j+1,i],grid[j+1,i+1]
    lo,hi=a+u*(b-a),c+u*(d-c)
    dx=(1-v)*(b-a)+v*(d-c)
    return lo+v*(hi-lo), dx, hi-lo


class Plate:
    def __init__(self, exposure, span, pitch, stride, holdout):
        z,n,valid,_,ratio=at_scale(exposure,pitch)
        h,w=z.shape
        mask=cv2.resize(np.float32(exposure.domain),(w,h),interpolation=cv2.INTER_AREA)>=.5
        sdf=distance(mask)/(exposure.camera.scale*np.sqrt(ratio.prod()))
        self.e=exposure
        self.ratio=ratio
        self.grid=np.float32(np.dstack((z,n,sdf,valid)))
        y,x=np.mgrid[0:h:stride,0:w:stride].reshape(2,-1)
        uv=(np.c_[x,y]+.5)/ratio-.5
        # Reserve spatial blocks for a separate sensor-to-sensor report.
        blocks=np.floor(uv/(span*exposure.camera.scale*.15)).astype(int)
        withheld=(3*blocks[:,0]+blocks[:,1])%5==1
        use=((valid[y,x]>.8) & (n[y,x,2]>.18) & (withheld==holdout))
        self.xyz=np.c_[uv[use],z[y[use],x[use]]]
        self.local=n[y[use],x[use]].astype(float)
        self.train=(not holdout)
        self.split=span*exposure.camera.scale*.15

    def track(self, par, pivot, span):
        self.cams=[camera_at(self.e.camera,p,pivot,span)
                   for p in (par+np.vstack([np.zeros((1,7)),np.eye(7)*1.e-5]))]
        self.world=np.stack([c.unproject(self.xyz) for c in self.cams])
        self.normal=np.stack([self.local@c.R for c in self.cams])


def tangency_weight(a,c,q,pred,du,dv,sdf,span):
    """Support for a source sample on the apparent contour of another camera.

    A sensor looking across the normal sees a potential extremum. Prefer
    normals facing the *outside* of that particular contour, so a hidden
    fold or the other half of a narrow silhouette can't attract a ray.
    """
    direction=(c.unproject(q+[0.,0.,1.])-a.world[0])@c.R.T
    incidence=scalar(pred,direction)/np.maximum(np.linalg.norm(direction,axis=1),1.e-9)
    outward=np.c_[-du[:,4],dv[:,4]]
    align=scalar(pred[:,:2],outward)/np.maximum(np.linalg.norm(outward,axis=1),1.e-9)
    return (np.exp(-.5*((incidence/.16)**2+(sdf/(span*.14))**2)) *
            np.clip(align,0.,1.)**4 * a.local[:,2]**.5)


def link(a,b,span,*,outline=1.,detail=.8,contact=0.):
    """A first-order symmetric point-to-plane and normal residual on source rays."""
    c=b.cams[0]
    q=c.project(a.world[0])
    pred=a.normal[0]@c.R.T
    uv=(q[:,:2]+.5)*b.ratio-.5
    h,w,_=b.grid.shape
    y,x=uv[:,1],uv[:,0]
    inside=(x>=0)&(x<w-1)&(y>=0)&(y<h-1)
    if a.train:
        blocks=np.floor(q[:,:2]/b.split).astype(int)
        inside&=(3*blocks[:,0]+blocks[:,1])%5!=1
    data,du,dv=derivative(b.grid,uv)
    cos=np.minimum(pred[:,2],data[:,3])
    dp=(q[:,2]-data[:,0])/span
    dn=pred-data[:,1:4]
    diff=scalar(dn,dn)
    error=dp/0.09
    support=inside&(cos>.1)&(data[:,5]>.8)&(dp>-.29)&(dp<.36)&(diff<1.6)
    weight=(np.maximum(cos,.01)**.6*a.local[:,2]**.45 /
            np.sqrt(1.+error**2+diff/.18))
    normal_weight=detail*weight*support/.23
    depth_weight=weight*support/.053
    outside=inside&(data[:,4]<0)&(data[:,4]>-.42*span)
    rim_weight=outline*outside/(span*.055*np.sqrt(1.+(data[:,4]/(.12*span))**2))
    mask=support | outside
    if contact:
        conf=tangency_weight(a,c,q,pred,du,dv,data[:,4],span)
        active=inside&(np.abs(data[:,4])<.30*span)&(conf>.01)
        rim_weight=np.hypot(rim_weight,contact*conf*active/(span*.042))
        mask|=active
    if not b.e.silhouette:
        rim_weight*=.22
    if mask.sum()<5:return None
    ids=np.flatnonzero(mask)
    depth=dp[ids]*depth_weight[ids]
    normals=dn[ids]*normal_weight[ids,None]
    rim=data[ids,4]*rim_weight[ids]
    value=np.column_stack([depth,normals,rim])
    if not a.train:
        return (np.abs(dp[support])*span,np.rad2deg(np.arccos(
            np.clip(scalar(pred[support],data[support,1:4]),-1,1))),
            -data[outside,4],inside.sum(),support.sum())
    points=a.world[:,ids]
    vectors=a.normal[:,ids]
    movement=np.concatenate([c.project(points[1:]),
                             np.stack([k.project(points[0]) for k in b.cams[1:]])])
    tilt=np.concatenate([vectors[1:]@c.R.T,
                         np.stack([vectors[0]@k.R.T for k in b.cams[1:]])])
    dq=(movement-q[ids])*1.e5
    dh=(tilt-pred[ids])*1.e5
    dt=dq[...,0,None]*(du[ids]*b.ratio[0])+dq[...,1,None]*(dv[ids]*b.ratio[1])
    count=len(dq)
    if hasattr(b,'range_origin'):
        # The receiver's calibrated depth also changes with its log gain.
        dt[len(a.cams)-1+7,:,0]+=data[ids,0]-b.range_origin
    j=np.empty((count,len(ids),5))
    j[:,:,0]=(dq[:,:,2]-dt[:,:,0])*(depth_weight[ids]/span)
    j[:,:,1:4]=(dh-dt[:,:,1:4])*normal_weight[ids,None]
    j[:,:,4]=dt[:,:,4]*rim_weight[ids]
    jac=j.reshape(count,-1)
    return jac@jac.T,jac@value.ravel(),float(np.sum(value*value))


def camera_report(plates,span,par,pivot):
    result={}
    for i,a in enumerate(plates):
        a.track(par[i],pivot,span)
    for i,a in enumerate(plates):
        terms=[link(b,a,span) for b in plates if b is not a]
        terms=[r for r in terms if r is not None]
        if not terms:
            raise ValueError("No independent sensor support")
        dz,dn,edge=[np.concatenate([r[j] for r in terms]) for j in range(3)]
        xy=sum(int(r[3]) for r in terms)
        common=sum(int(r[4]) for r in terms)
        def pair(x):return np.percentile(x,[50,95]).tolist() if len(x) else []
        result[a.e.name]=dict(covered=common,inFrame=xy,depth=pair(dz),normal=pair(dn),
                              outside=len(edge),excess=pair(edge))
    return result


def check_rays(source, target, first, second):
    """Project a fixed set of held-out samples, with no error-based clipping.

    Back-facing rays and samples outside the receiver are counted separately.
    Range and normal conflict (including potential foreground occlusion) is
    evaluated even if the optimizer would have discarded the correspondence.
    """
    points = first.unproject(source.xyz)
    predicted = second.project(points)
    normal = source.local @ first.R @ second.R.T
    uv = (predicted[:, :2]+.5)*target.ratio-.5
    h,w,_ = target.grid.shape
    inside = ((uv[:, 0]>=0) & (uv[:, 0]<w-1) & (uv[:, 1]>=0) & (uv[:, 1]<h-1))
    data = derivative(target.grid,uv)[0]
    facing = (normal[:,2]>.1) & (data[:,3]>.1)
    supported = inside & (data[:,5]>.8) & facing
    dz = predicted[:,2]-data[:,0]
    observed = data[:,1:4]
    observed = observed/np.maximum(np.linalg.norm(observed, axis=1, keepdims=True),1.e-7)
    dn = np.rad2deg(np.arccos(np.clip(scalar(normal,observed),-1,1)))
    return supported,dz,dn,inside,(data[:,4]<0) & inside


def paired_report(plates, adjusted, *, adjusted_ranges=None):
    """Compare identical source rays and receivers across two calibrations.

    These blocks were held out of the bundle adjustment only. Initial
    registration and range decoding have already seen the whole captures.
    """
    results = {}
    if len(plates)!=len(adjusted) or len(plates)<2:
        raise ValueError("Both calibrations must have the same sensors")
    for i, receiver in enumerate(plates):
        joint=[]
        for j, source in enumerate(plates):
            if j==i: continue
            a = check_rays(source, receiver, source.e.camera, receiver.e.camera)
            src, dst = (source, receiver) if adjusted_ranges is None else (adjusted_ranges[j], adjusted_ranges[i])
            b = check_rays(src, dst, adjusted[j], adjusted[i])
            joint.append(np.vstack((*a,*b)))
        s0,dz0,dn0,f0,o0,s1,dz1,dn1,f1,o1 = np.hstack(joint)
        use = (s0>0) & (s1>0)
        def summarize(value):
            return np.percentile(np.abs(value[use]),[50,95]).tolist() if use.any() else []
        def score(z,n,f,o):
            return dict(depth=summarize(z),normal=summarize(n),inFrame=int(f.sum()),
                        outsideOutline=int(o.sum()))
        results[receiver.e.name] = dict(
            rays=len(use),matched=int(use.sum()),lost=int(s0.sum()-use.sum()),
            gained=int(s1.sum()-use.sum()),previous=score(dz0,dn0,f0,o0),
            adjusted=score(dz1,dn1,f1,o1))
    return results


def bundle(exposures,span,*,schedule=((.032,3,5),(.016,4,5)),strength=.012,debug=False,
           tangents=0.,tolerance=.043,fixed=1,**options):
    """Keep the first fixed cameras bit-identical, including their depth origins."""
    if type(fixed) is not int or not 1<=fixed<len(exposures):
        raise ValueError("Fix a nonempty prefix and leave at least one free camera")
    pivot=np.median(np.vstack([e.cloud(max(1,round(e.camera.scale*span*.1))) for e in exposures]),0)
    count=len(exposures)
    if tangents:
        from .tangency import Tangents,penalty
        lines=Tangents(exposures,span,pivot)
    par=np.zeros((count,7))
    limits=np.array([.078,.12,.064,.043,.09,.07,.155])
    test=[Plate(e,span,.017*span,3,True) for e in exposures]
    before=camera_report(test,span,par,pivot)
    for pitch,stride,iters in schedule:
        plate=[Plate(e,span,pitch*span,stride,False) for e in exposures]
        for it in range(iters):
            for i,a in enumerate(plate):
                a.track(par[i],pivot,span)
            h=np.zeros((7*count,7*count))
            g=np.zeros(7*count)
            loss=0.
            for i,a in enumerate(plate):
                for j,b in enumerate(plate):
                    if i==j or max(i,j)<fixed:continue
                    pair=link(a,b,span,**options)
                    if pair is None:continue
                    index=np.r_[7*i:7*i+7,7*j:7*j+7]
                    h[np.ix_(index,index)]+=pair[0]
                    g[index]+=pair[1]
                    loss+=pair[2]
            if tangents:
                lhs,rhs,extra=penalty(lines,par,tolerance)
                amount=tangents*sum(len(e.xyz) for e in plate)/(2.*len(lines.a))
                h+=amount*lhs
                g+=amount*rhs
                loss+=amount*extra
            prior=strength*np.concatenate([len(e.xyz)/(limits**2) for e in plate])
            reg=h+np.diag(prior+.035*np.diag(h))
            grad=g+prior*par.ravel()
            start=7*fixed
            move=np.linalg.solve(reg[start:,start:],-grad[start:]).reshape(-1,7)
            par[fixed:]+=np.clip(.85*move,-.6*limits,.6*limits)
            par[fixed:]=np.clip(par[fixed:],-2.75*limits,2.75*limits)
            if debug:
                print("Adjust",pitch,it,round(loss,1),np.round(abs(move).max(axis=0),4))
    after=camera_report(test,span,par,pivot)
    out=[replace(e,camera=test[i].cams[0]) if i>=fixed else e for i,e in enumerate(exposures)]
    return out,dict(pivot=pivot.tolist(),changes=par.tolist(),before=before,after=after,
                    paired=paired_report(test,[e.camera for e in out]),
                    cameras={e.name:e.camera.record() for e in out})

