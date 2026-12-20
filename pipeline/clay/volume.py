"""A continuous multi-scale deformation of the HM08 cage, including rig helpers."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
import cv2
from base import unit, normals, ramp
from conform import LID, EAR_EDGE, UPPER, LOWER, mirror
from raster import interp, sample
from multifit import depth_scale
from .project import outline, normal_field, visible, angular


def dot(x,y):
    return np.einsum('ij,ij->i',x,y)


def visible_side(camera):
    """0 is the negative-X ear, 1 the positive-X ear."""
    return int(camera.R[2,0]>0)


def controls(body,ids,h,span):
    """Quadratic B-splines with C1 continuity across lattice cells."""
    active=np.flatnonzero(body[:,1]>-3.1*span)
    u=body[active]/h
    nearest=np.floor(u+.5).astype(int)
    offsets=np.mgrid[-1:2,-1:2,-1:2].reshape(3,-1).T
    cells=nearest[:,None,:]+offsets
    x=np.abs(u[:,None,:]-cells)
    w=np.prod(np.where(x<.5,.75-x*x,.5*(1.5-x)**2),axis=2)
    grid,inv=np.unique(cells.reshape(-1,3),axis=0,return_inverse=True)
    fade=ramp(-3.1,-2.0,body[active,1]/span)
    B=sparse.csr_matrix(((w*fade[:,None]).ravel(),(active.repeat(27),inv.ravel())),
                        shape=(len(body),len(grid)))
    support=B[ids].max(0).toarray().ravel()>.006
    # Keep one layer of continuation cells for the skeleton and the neck.
    dist=cKDTree(grid[support]).query(grid)[0]
    use=dist<=1
    grid=grid[use]
    B=B[:,use].tocsr()
    links=cKDTree(grid).query_pairs(1.01,output_type='ndarray')
    D=sparse.csr_matrix((np.tile([1.,-1.],len(links)),(np.arange(len(links)).repeat(2),links.ravel())),
                        shape=(len(links),len(grid)))
    lap=D.T@D
    penalty=.08*sparse.eye(len(grid))+.47*lap+.16*(lap.T@lap)
    return B,penalty


def gradient_normals(o,p,t,n):
    hit,bar=p
    pred=np.zeros_like(o.normal,dtype='f')
    valid=hit>=0
    pred[valid]=unit(interp(n,t,hit[valid],bar[valid]))
    return pred


def pinna(o,v,t,n,hit,bar,center):
    """Match the folded ear in camera normals. Peak and improvement both matter."""
    s=o.cam.scale
    x,y=np.rint(o.cam.project(center)[:2]).astype(int)
    a,d=round(20*s),round(32*s)
    r,b=round(27*s),round(18*s)
    if x-a-r<0 or y-d-b<0 or x+a+r>o.w or y+d+b>o.h:
        return None
    def high(img):
        return cv2.GaussianBlur(img,(0,0),s)-cv2.GaussianBlur(img,(0,0),6*s)
    model=gradient_normals(o,(hit,bar),t,n)
    pred=high(model)[y-d:y+d,x-a:x+a]
    measured=high((o.normal*o.signs).astype('f'))[y-d-b:y+d+b,x-a-r:x+a+r]
    scores=cv2.matchTemplate(measured,pred,cv2.TM_CCORR_NORMED)
    j,i=np.unravel_index(scores.argmax(),scores.shape)
    delta=np.array([(i-r)/s,(b-j)/s,0.])@o.cam.R
    return dict(delta=delta.tolist(),peak=float(scores[j,i]),original=float(scores[b,r]))


def field_rows(o,v,t,n,buff,area):
    pos,hit,bar,z=buff
    R=o.cam.R
    view=n@R.T
    valid=visible(pos,z,o,view)&(v[:,1]>-122)
    if valid.sum()<100:
        return
    quality=valid*ramp(.36,.86,view[:,2])
    quality*=1-(1-o.confidence)*ramp(-41,-65,v[:,1])*ramp(-88,-28,v[:,2])
    if o.normal is not None:
        measured=normal_field(o,pos,view,valid)
        angles=angular(measured,view)
        quality*=ramp(70,21,angles)
    if o.depth is None:
        return
    raw=sample(o.depth,pos[:,:2])
    a,b,confidence=depth_scale(raw[valid],pos[valid,2])
    err=raw*a+b-pos[:,2]
    w=quality*area*confidence/(1+(err/7)**2)
    ix=np.flatnonzero(w>.005)
    return ix,np.clip(err[ix],-6,6),w[ix],confidence


def solve_volume(body,surface,panels,span,settings,*,planes=False):
    """Iterate registered contour, relative depth and ear correspondences.
    The same smooth warp reaches the body, landmarks and the rig helper cubes."""
    stats=[]
    fixed=body.copy()
    # These are the measured anchors used by the frontal warp, not independent
    # anatomical dimensions. Constrain only their frontal projection.
    sites=[133,135,294,317,474,493,455,496,747]
    for ids in [LID[::3],[7086,7191]]:
        sites.extend(ids)
        sites.extend(mirror()[ids])
    sites=np.asarray(sites)
    t=surface.tri
    ears=body[np.array([mirror()[EAR_EDGE],EAR_EDGE])].mean(1)
    constraints={}
    for spacing,iterations in settings:
        B,P=controls(body,surface.ids,spacing*span,span)
        nb=B.shape[1]
        Bs=surface.S@B[surface.ids]
        prior=sparse.block_diag([P]*3,format='csr')
        accum=np.zeros(3*nb)
        for iteration in range(iterations):
            v=surface.smooth(body)
            n=normals(v,t)
            a,b,c=v[t].transpose(1,0,2)
            area=np.bincount(t.ravel(),np.repeat(np.linalg.norm(np.cross(b-a,c-a),axis=1)/6,3),minlength=len(v))
            system=prior.copy()
            rhs=-prior@accum
            info={}
            def add(L,target,weight):
                nonlocal system,rhs
                W=L.multiply(np.asarray(weight)[:,None])
                system+=W.T@L
                rhs+=W.T@target
            def constrain(L,A,target,weight):
                add(sparse.hstack([L.multiply(w[:,None]) for w in A.T],format='csr'),target,weight)
            for axis in (0,1):
                direct=np.zeros((len(sites),3))
                direct[:,axis]=1
                constrain(B[sites],direct,(fixed[sites]-body[sites])[:,axis],np.full(len(sites),12.))
            matches={}
            for name,o in panels.items():
                xy,line,i,bar,buff=outline(o,v,t)
                x,y=xy.T
                R=o.cam.R
                d=(.72-o.sdf[y,x])/o.cam.scale
                grad=o.cam.pull(line,o.gradient[y,x]*[1,-1]@R[:2])
                # Area on a ring of the image boundary is comparable between
                # views despite different resolutions. Do not fit the cut edge.
                weight=1/(o.cam.scale*(1+(d/14)**2))*ramp(-141,-105,line[:,1])
                weight*=getattr(o,'outlineWeight',1 if name in ('front','left','right','rear') else .47)
                # Downweight the visible silhouette of growth below the lips.
                weight*=1-(1-o.confidence)*ramp(-41,-65,line[:,1])*ramp(-88,-28,line[:,2])
                stencil=sparse.csr_matrix((bar.ravel(),(np.arange(len(xy)).repeat(3),i.ravel())),
                                           shape=(len(xy),len(v)))
                constrain(stencil@Bs,grad,np.clip(d,-13,13),weight)
                info[name]=dict(contourMm=float(np.median(abs(d))))
                if o.normal is None and o.depth is None:
                    continue
                if planes:
                    from .bundle import depth_planes
                    rows=depth_planes(o,v,t,n,buff,area,span)
                    if rows is not None:
                        ix,plane,err,w,data=rows
                        # Area samples vs a one-dimensional contour. A patch
                        # one pupil span deep has the mass of its rim.
                        constrain(Bs[ix],plane,err,w/span)
                        info[name].update(data)
                else:
                    rows=field_rows(o,v,t,n,buff,area)
                    if rows is not None:
                        ix,err,w,conf=rows
                        direct=Bs[ix]
                        add(sparse.hstack([direct*r for r in R[2]],format='csr'),err,w*.004)
                        info[name]['depthConfidence']=float(conf)
                if not stats and name in ('left','right') and o.normal is not None and hasattr(o,'signs'):
                    k=visible_side(o.cam)
                    ids=(EAR_EDGE if k else mirror()[EAR_EDGE])
                    center=body[ids].mean(0)
                    match=pinna(o,v,t,n@R.T,buff[1],buff[2],center)
                    if match:
                        matches[k]=match
                        info[name]['pinna']=match
            if len(matches)==2:
                diff=np.linalg.norm(np.subtract(matches[0]['delta'],matches[1]['delta']))
                trust=ramp(14.,6.,diff)
                for k,match in matches.items():
                    ids=EAR_EDGE if k else mirror()[EAR_EDGE]
                    confidence=trust*ramp(.15,.42,match['peak'])*ramp(.015,.135,match['peak']-match['original'])
                    constraints[k]=(ears[k]+match['delta'],confidence)
            for k,(goal,confidence) in constraints.items():
                ids=EAR_EDGE if k else mirror()[EAR_EDGE]
                distance=goal-body[ids].mean(0)
                for axis in (1,2):
                    vdir=np.zeros((len(ids),3))
                    vdir[:,axis]=1.
                    constrain(B[ids],vdir,np.full(len(ids),distance[axis]),np.full(len(ids),confidence*5))
            delta=spsolve(system.tocsc(),rhs)
            step=B@delta.reshape(3,-1).T
            scale=min(.9,.38*spacing*span/max(.001,np.max(np.linalg.norm(step,axis=1))))
            body=body+scale*step
            accum+=scale*delta
            stats.append(dict(spacingInSpans=spacing,iteration=iteration,motion=float(abs(step).max()*scale),views=info))
    return body,stats
