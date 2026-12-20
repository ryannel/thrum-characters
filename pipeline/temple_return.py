"""Preserve the visible gap immediately above a well-supported ear.

The broad temporal fit works above the brow. At a low ear the temple
can still cover the beginning of the helix. Measure the short inward
taper relative to the ear in *each* photograph. Do nothing where the
scalp is already narrow, a junction is uncertain, or the views disagree.
"""
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve
from raster import raster,sample
from deformation_quality import relax
from pinna_relief import limit_movement


def turn(mask,rate,rim):
    """Last exterior rows before the strong outward turn onto the ear."""
    width=mask.shape[1]
    edge=width-1-mask[:,::-1].argmax(1)
    edge=np.where(mask.any(1),edge,-1)
    slope=gaussian_filter1d(edge.astype(float),rate*.5,order=1)
    use=abs(np.arange(len(edge))/rate-1.6*rim)<rim/2.
    high=np.argmax(np.where(use,slope,0.))
    if slope[high]<1. or high<rate*rim:return
    loc=high-np.arange(1,round(rate*rim)+1)
    x=edge[loc]
    if x.min()<rate or x.max()>=width-rate:return
    return loc,x


def crowded(mesh,front,guide,rate,px,pitch,rim):
    obs=[turn(q,rate,rim) for q in (mesh,front,guide)]
    if not all(obs):return
    (row,here),(y,x),(gy,gx)=obs
    if np.ptp([row[0],y[0],gy[0]])>rate*rim/2.:return
    # The second camera can put the whole temple farther from the eye.
    # Remove that offset on the upper half, outside the proposed repair.
    goal=x.astype(float)
    ref=gx-np.median((gx-goal)[len(x)//2:])
    # Require two native pixels of occlusion over at least the 5 pixel
    # silhouette closing kernel, contiguous with the attachment.
    live=((here-goal)*px/rate>2.)&((here-ref)*pitch/rate>2.)
    rows=np.flatnonzero(live[:len(x)//2])
    if not len(rows):return
    run=np.split(rows,np.flatnonzero(np.diff(rows)>1)+1)[0]
    kernel=5.*rate/min(px,pitch)
    if len(run)<kernel or run[0]>kernel:return
    return row,here,y,goal,ref,run


def release(fit,side,field,support,guide,rest,S,tri,d,rim,W,coarse,rate):
    """Move the supporting temple, independently of the cartilage cage."""
    px=fit.scale*.01
    raw,pitch,center=guide
    dist=S@d
    top=dist<rim*.15
    p=S@rest
    if not top.any():return
    origin=np.array([(p[top,0]*side).max()-3.*rim,-p[top,1].max()-1.6*rim,0.])
    n=int(np.ceil(3.5*rim*rate))
    y,x=np.indices((n,n))
    xy=np.stack([(x/rate+origin[0])*side,y/rate+origin[1]],axis=2)
    uv=xy*px+fit.center
    src=sample(field,uv)>0
    aux=sample(raw,xy*pitch+center)>0
    def draw(v):return raster((S@v*[side,-1.,1.]-origin)*[rate,rate,1.],tri,n,n)
    at,b,_=draw(rest)
    pair=crowded(at>=0,src,aux,rate,px,pitch,rim)
    if pair is None:return
    row,x,col,target,ref,ids=pair
    if np.min(sample(support,uv[col[ids],target[ids].astype(int)]))<.5:return

    def stencil(hit,weights,edge):
        corners=tri[hit[row,edge]]
        wt=weights[row,edge]
        return sparse.csr_matrix((np.c_[1.-wt.sum(1),wt].ravel(),corners.ravel(),
                                  np.arange(len(edge)+1)*3),shape=(len(edge),len(p)))
    G=stencil(at,b,x)
    # A row just touching the top of the helix cannot locate the temple.
    ids=ids[(G@dist)[ids]>rim]
    if len(ids)*min(px,pitch)<5.*rate:return
    delta=np.minimum(0.,(target-x)/rate)
    peak=np.max(abs(delta[ids]))
    if peak>rim/2.:return
    pts=G@p
    low=pts.min(0)-[rim,.9*rim,2.*rim]
    high=pts.max(0)+[rim,.5*rim,2.*rim]
    active=(d>rim)&np.all((rest>low)&(rest<high),1)
    if not active.any():return
    L=(sparse.eye(len(rest))-W)[:,active]
    prior=L.T@L+sparse.eye(L.shape[1])*.04
    weight=np.full(len(x),1./rate)
    weight[ids]*=min(px,pitch)
    move=np.zeros_like(rest)
    best=float('inf')
    saved=None
    # Rerasterise. Moving only the first triangle can reveal a different
    # one along the same sightline. Always solve relative to the input.
    for _ in range(8):
        if saved is not None:
            hit,bar,_=draw(rest+move)
            xx=n-1-(hit[row,::-1]>=0).argmax(1)
            if (hit[row,xx]<0).any():break
            G=stencil(hit,bar,xx)
            err=(target-xx)/rate
            loss=(err**2*weight).sum()
            if loss>=best:break
            best=loss
            saved=move.copy()
        else:
            saved=move.copy()
            err=delta
        J=G@S[:,active]
        H=J.T.multiply(weight*(G@dist>rim))
        rhs=H@(err+J@move[active,0]*side)
        move[active,0]=side*spsolve((H@J+.2*prior).tocsc(),rhs)
        move*=min(1.,(peak+2./px)/max(1.e-6,np.max(abs(move))))
    stack=sparse.vstack([sparse.eye(len(rest)),S],format='csr')
    faces=np.vstack([coarse,tri+len(rest)])
    adjust,_=relax(rest,saved,active,W,stack,faces,strict=True)
    trial=limit_movement(rest,saved+adjust,coarse,S,tri,W)
    new=draw(rest+trial)[0]>=0
    edge=n-1-new[row,::-1].argmax(1)
    def score(width):
        return np.mean(np.abs(width[ids]-np.stack([target[ids],ref[ids]])),1)/rate
    before,after=score(x),score(edge)
    if not np.all(after<before):return
    if np.count_nonzero(new!=src)>=np.count_nonzero((at>=0)!=src):return
    return trial,dict(rows=len(ids),beforeMm=before.round(4).tolist(),afterMm=after.round(4).tolist(),
                      peakMm=float(np.linalg.norm(trial,axis=1).max()))
