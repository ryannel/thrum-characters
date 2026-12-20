"""Preserve the dip between the temple and the top of a visible helix.

The closest silhouette point in the frontal camera often belongs to the
temple. Trace the ear *below* that edge. Require both the source and the
registered scan to support the same change relative to the free rim.
Coordinates are in the pupil frame, in model millimetres.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from base import ramp
from cameras import camera_matrix,project
from raster import read,raster,sample,interp
from skincam import silhouette
from pinna_relief import limit_movement
from deformation_quality import relax


def reference(fit):
    folder=fit.d/'scan'
    if not (folder/'face.png').is_file():return
    raw=read(folder/'face.png')
    if raw.shape[:2]!=(2048,2048):return
    cam=camera_matrix(fit,0)
    px=cam[2]/100.
    center=project(np.array([[0.,fit.eye_y,fit.eye_z]]),cam)[0,:2]
    return silhouette(raw).astype('f')-.5,px,center


def edge(plane,guess,rate):
    """Match the downward crossing nearest the predicted roll in a column."""
    crosses=(plane[:-1]<=0.)&(plane[1:]>0.)
    dist=abs(np.arange(1,len(plane))[:,None]-guess)
    i=np.argmin(np.where(crosses,dist,np.inf),axis=0)+1
    j=np.arange(len(i))
    gradient=plane[i,j]-plane[i-1,j]
    at=i-plane[i,j]/np.maximum(1.e-6,gradient)
    return at,gradient*rate,crosses.any(0)


def supported(x,observed,target,guide,weight,dist,px,pitch,rim):
    """Use a run wider than the 5 pixel silhouette closing kernel.

    Independent camera placement may shift both ends together. Subtract
    the shift at the free roll before testing the root. Two pixels is
    the radius of that same kernel in each image.
    """
    trusted=(weight>.5)&np.isfinite(guide)
    if not trusted.any():return
    crest=trusted&(target<=target[trusted].min()+2./px)
    if np.count_nonzero(crest)<3 or not (crest&(dist<rim/3.)).any():return
    offset=np.median((guide-target)[crest])
    if abs(offset)>rim/2.:return
    expected=guide-offset
    a=target-observed
    b=expected-observed
    # These are slightly different cameras. A small horizontal offset can
    # amplify their difference at a steep root. Only borrow the direction.
    live=trusted&(dist>=rim/3.)&(np.abs(a)*px>2.)&(np.abs(b)*pitch>2.)&(a*b>0.)
    idx=np.flatnonzero(live)
    if len(idx)<2:return
    groups=np.split(idx,1+np.flatnonzero((np.diff(idx)>1)|
        (np.diff(x[idx])>2./min(px,pitch))|(np.diff(np.sign(a[idx]))!=0.)))
    valid=[g for g in groups if np.ptp(x[g])*min(px,pitch)>=5.]
    if not valid:return
    both=np.concatenate(valid)
    return both,offset


def trace(fit,side,field,support,guide,points,tri,dist,rim,rate):
    # The upper attachment can be visible even when the head masks the
    # same column higher up. Only accept triangles on the ear itself.
    top=dist<rim*.15
    if not top.any():return
    x0=(points[top,0]*side).max()-3.*rim
    y0=-points[top,1].max()-rim
    n=int(np.ceil(3.5*rim*rate))
    grid=np.array([x0,y0,0.])
    q=(points*[side,-1.,1.]-grid)*[rate,rate,1.]
    at,w,_=raster(q,tri,n,n)
    inside=at>=0
    d=np.full(at.shape,np.inf)
    d[inside]=interp(dist[:,None],tri,at[inside],w[inside]).ravel()
    entrances=inside[1:]&~inside[:-1]&(d[1:]<rim)
    row=entrances.argmax(0)+1
    px=fit.scale*.01
    raw,pitch,center=guide
    y,x=np.indices(at.shape)
    xy=np.stack([(x/rate+x0)*side,y/rate+y0],axis=2)
    uv=xy*px+fit.center
    src,slope,valid=edge(sample(field,uv),row,rate)
    two,_,ok=edge(sample(raw,xy*pitch+center),src,rate)
    use=entrances.any(0)&valid&(abs(row-src)<rate*rim/2.)&(row<2.*rim*rate)
    j=np.flatnonzero(use)
    if not len(j):return
    i=row[j]
    b=w[i,j]
    weights=np.c_[1.-b.sum(1),b]
    matrix=sparse.csr_matrix((weights.ravel(),tri[at[i,j]].ravel(),np.arange(len(i)+1)*3),
                             shape=(len(i),len(points)))
    confidence=sample(support,uv[np.rint(src[j]).astype(int),j])*ramp(.3,.7,slope[j])
    return dict(x=j/rate+x0,observed=(i-.5)/rate+y0,target=src[j]/rate+y0,
                guide=np.where(ok[j],two[j]/rate+y0,np.nan),weight=confidence,dist=d[i,j],
                matrix=matrix)


def vertical(arc,G,rest,S,dist,rim,active,prior,rate,scale):
    """Keep the free roll in the solve so the ear cannot simply drop."""
    J=G@S[:,active]
    err=arc['observed']-arc['target']
    weight=arc['weight']*ramp(rim,.7*rim,arc['dist'])*ramp(rim/2.,rim/4.,abs(err))
    # Weight a residual by the number of resolvable edge widths. Fit the
    # slope across one closing kernel as well as the height. Do not span
    # columns in which the ear disappears behind the temple.
    weight*=np.maximum(1.,np.abs(err)*scale/2.)
    if not (weight>0.).any():return
    H=J.T.multiply(weight*(scale/rate))
    stride=max(1,int(round(5.*rate/scale)))
    if len(err)<=stride:return
    stable=(arc['x'][stride:]-arc['x'][:-stride])<=(stride+.5)/rate
    step=J[stride:]-J[:-stride]
    effort=stable*np.minimum(weight[stride:],weight[:-stride])
    slope=step.T.multiply(effort*(scale/rate))
    move=np.zeros_like(rest)
    move[active,1]=spsolve((H@J+prior+slope@step).tocsc(),H@err+slope@(err[stride:]-err[:-stride]))
    bound=np.max(abs(err[weight>0.]))+2./scale
    move*=min(1.,bound/max(1.e-8,np.max(abs(move))))
    # Restrict the solve to the upper roll, then protect both resolutions.
    top=(S@rest)[dist<rim*.15,1].max()
    move[:,1]*=ramp(1.5*rim,.5*rim,np.abs(rest[:,1]-top))
    return move


def refine(fit,side,field,support,guide,rest,S,tri,d,rim,W,active,prior,coarse):
    from temple_return import release
    from auricle import stable
    if guide is None:return
    px=fit.scale*.01
    pitch=guide[1]
    if not np.isfinite([px,pitch]).all() or min(px,pitch)<1.:return
    rate=int(np.clip(np.ceil(max(px,pitch)),6,16))
    dist=S@d
    def observe(v):
        return trace(fit,side,field,support,guide,S@v,tri,dist,rim,rate)
    def landmarks(v):
        arc=observe(v)
        if not arc:return
        G=arc.pop('matrix')
        pair=supported(**arc,px=px,pitch=pitch,rim=rim)
        if pair:return arc,G,*pair
    state=landmarks(rest)
    if not state:return
    taper=release(fit,side,field,support,guide,rest,S,tri,d,rim,W,coarse,rate)
    shift=np.zeros_like(rest)
    if taper:
        check=landmarks(rest+taper[0])
        if check:
            shift=taper[0]
            state=check
    arc,_,idx,offset=state
    target=np.stack([arc['target'][idx],arc['guide'][idx]-offset])
    columns=arc['x'][idx]
    before=np.mean(np.abs(arc['observed'][idx]-target),1)
    best=before
    stack=sparse.vstack([sparse.eye(len(rest)),S],format='csr')
    faces=np.vstack([coarse,tri+len(rest)])
    base=stack@rest
    passes=0
    # The first step can reveal a hidden part of the curl. Re-evaluate the
    # support on that edge. Bound the total deformation from the original
    # cage and require improvement on both original sets of columns.
    while state and passes<3:
        motion=vertical(*state[:2],rest+shift,S,dist,rim,active,prior,rate,min(px,pitch))
        if motion is None:break
        move=shift+motion
        adjust,_=relax(rest,move,active,W,stack,faces,strict=True)
        trial=limit_movement(rest,move+adjust,coarse,S,tri,W)
        delta=stack@trial
        local=faces[np.any((np.linalg.norm(delta,axis=1)>1.e-6)[faces],axis=1)]
        if not stable(base,base+delta,local):break
        check=observe(rest+trial)
        if not check:break
        gaps=np.abs(columns[:,None]-check['x'])
        if gaps.min(1).max()>1.1/rate:break
        after=np.mean(np.abs(check['observed'][gaps.argmin(1)]-target),1)
        if not np.all(after<best):break
        shift,best=trial,after
        passes+=1
        state=landmarks(rest+shift)
    if not passes:return
    note=dict(columns=len(idx),beforeMm=before.round(4).tolist(),afterMm=best.round(4).tolist(),
              passes=passes,peakMm=float(np.linalg.norm(shift,axis=1).max()))
    if taper and np.any(shift[~active]):note['temple']=taper[1]
    return shift,note
