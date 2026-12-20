"""Prevent an observed ear from also being painted on the adjacent scalp.

An interior contour doesn't determine a side camera. Compare the same
folds on the neighbouring three-quarter view and the profile. A local
registration applies only to the material and cannot move the head or
change the camera measurements. Reject spurious matches against displaced
patches of the same view and check both ends on withheld spatial blocks.
"""
import cv2
import numpy as np
from base import ramp
from raster import interp, raster, sample
from surface_light import regions


def detail(image,pitch):
    l=np.log(np.maximum(10.,cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype('f')))
    def blurred(mm):
        return cv2.GaussianBlur(l,(0,0),mm*pitch)
    return np.tanh((blurred(.75)-blurred(4.5))/.18)


def match(source,target,mask,pitch,span):
    """Match two crops at the same model scale. Do not select a scale
    from a hard-coded head dimension or correlate the white background."""
    centre=(np.array(mask.shape[::-1])-1.)*.5
    support=(mask>.16)&(source.min(2)<224)
    y,x=np.nonzero(support)
    if len(x)<200:
        return None
    scale=span*pitch
    # Hold out contiguous regions. A one-pixel checkerboard would leak
    # the same smoothed ridge into neighbouring fit and validation samples.
    check=(np.floor(x/(.072*scale))+np.floor(y/(.072*scale)))%4==0
    if min(check.sum(),(~check).sum())<60:
        return None
    fit=support.copy()
    fit[y[check],x[check]]=False
    src=source.copy()
    src[source.min(2)>=224]=np.median(source[support],axis=0)
    a=detail(src,pitch)
    b=detail(target,pitch)
    if min(a[support].std(),b.std())<1.e-4:
        return None
    box=np.s_[y.min():y.max()+1,x.min():x.max()+1]
    result=[]
    for sx in (.8,.92,1.,1.15,1.3,1.4):
        for sy in (.89,1.,1.12):
            size=np.rint([(np.ptp(x)+1)*sx,(np.ptp(y)+1)*sy]).astype('i')
            if max(size)>=min(mask.shape):
                continue
            templ=cv2.resize(a[box],size)
            mk=cv2.resize(fit[box].astype('f'),size)
            corr=cv2.matchTemplate(b,templ,cv2.TM_CCORR_NORMED,mask=mk)
            yy,xx=np.indices(corr.shape)
            dx=(xx+sx*(centre[0]-x.min())-centre[0])/scale
            dy=(yy+sy*(centre[1]-y.min())-centre[1])/scale
            radius=dx*dx+dy*dy
            merit=np.where(np.isfinite(corr)&(radius<.45**2),corr,-2.)-.04*radius/.32**2
            at=np.unravel_index(merit.argmax(),merit.shape)
            result.append((merit[at],np.array([dx[at],dy[at]]),np.array([sx,sy])))
    if not result:
        return None
    _,move,stretch=max(result,key=lambda r:r[0])
    sites=np.c_[x[check],y[check]].astype('f')
    target_xy=(sites-centre)*stretch+centre+move*scale
    reference=a[y[check],x[check]]
    def similarity(xy,part=slice(None)):
        i=reference[part]
        j=sample(b,xy[part])
        return float(np.clip((i@j)/np.sqrt((i@i)*(j@j)+1.e-7),-1.,1.))
    upper=sites[:,1]<centre[1]
    if min(upper.sum(),(~upper).sum())<25:
        return None
    halves=[similarity(target_xy,k) for k in (upper,~upper)]
    null=[similarity(target_xy+.27*scale*np.array([np.sin(a),np.cos(a)]))
          for a in np.arange(12)*np.pi/6.]
    score=similarity(target_xy)
    before=similarity(sites)
    aligned=(score>max(null) and score>np.mean(null)+2*np.std(null) and
             min(halves)>0 and score>before and
             np.median(np.linalg.norm(sites-target_xy,axis=1))>1.)
    return dict(applied=bool(aligned),offsetMm=(move*span).tolist(),scale=stretch.tolist(),
                initial=before,score=score,sections=halves,displacedPeak=max(null),
                testSites=int(check.sum()))


def crop(o,v,f,tag,span):
    proj=o.cam.project(v)
    visible=(tag>.56)&(v[:,0]*o.rot[2,0]>0)
    if visible.sum()<40:
        return
    b=proj[visible,:2]
    centre=(b.max(0)+b.min(0))*.5
    # Frame the full ear with a search margin on both axes.
    width=380
    pitch=width/(2.10*span)
    origin=(width-1)*.5
    xy=(proj[:,:2]-centre)*pitch/o.cam.scale+origin
    hit,bar,_=raster(np.c_[xy,proj[:,2]],f,width,width)
    ear=interp(tag[:,None],f,hit,bar)[:,:,0]*(hit>=0)
    pt=np.mgrid[:width,:width][::-1].transpose(1,2,0)
    photo=sample(o.rgb,((pt-origin)*o.cam.scale/pitch+centre+.5)*4-.5)
    return photo,ear,centre,pitch


def guards(o,v,f,tag,span,centre=None,alignment=None):
    """Exclude the displaced silhouette from non-ear votes in this camera.

    The buffer is in the original, unwarped camera. Correct coordinates
    only after depth testing. Preserve smooth support at the attachment.
    """
    proj=o.cam.project(v)
    hit,bar,depth=raster(proj,f,o.w,o.h)
    ear=interp(tag[:,None],f,hit,bar)[:,:,0]*(hit>=0)
    if ear.max()<.55:
        return
    px=o.cam.scale*span
    displacement=np.zeros((o.h,o.w,2),'f')
    away,nearest=cv2.distanceTransformWithLabels((ear<.24).astype('uint8'),cv2.DIST_L2,5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    # An ear over the skull creates a large depth jump at its free
    # edge. At the root the depth is continuous. Suppressing projection
    # on the attached side can cut a line straight through a sideburn.
    z=np.zeros(int(nearest.max())+1,'f')
    z[nearest[ear>=.24]]=depth[ear>=.24]
    behind=z[nearest]-depth
    occlusion=ramp(.018,.072,behind/span)*ramp(.205,.042,away/px)
    if alignment and alignment['applied']:
        move=np.array(alignment['offsetMm'])*o.cam.scale
        stretch=np.array(alignment['scale'])
        # Feather over more than 1.5 times the shift, the peak derivative
        # of smoothstep. A hard local translation would duplicate skin at
        # one end of the support and leave a discontinuity at the other.
        radius=max(.42*px,2.1*np.linalg.norm(move))
        y,x=np.where(away<radius)
        d=away[y,x,None]
        displacement[y,x]=((np.c_[x,y]-centre)*(stretch-1)*ramp(.36*px,0.,d)
                            +move*ramp(radius,0.,d))
    vote=1.-occlusion
    o.ear_lookup=np.dstack([displacement,vote]).astype('f')


def prepare(panels,part,origin,span):
    pos,uv,_,_,_,f,_=part.frame()
    v=np.float32((pos-origin)*100.)
    ear=regions()[6]
    tag=sample(ear,uv*[len(ear),-len(ear)]+[-.5,len(ear)-.5])
    records={}
    for side in ('left','right'):
        if side not in panels or side+'45' not in panels:
            continue
        a,b=panels[side+'45'],panels[side]
        first,second=[crop(o,v,f,tag,span) for o in (a,b)]
        record=centre=None
        if first and second:
            centre=second[2]
            record=match(first[0],second[0],first[1],first[3],span)
        records[side]=record
        guards(b,v,f,tag,span,centre,record)
    for k,o in panels.items():
        if k not in ('left','right') and not k.startswith('extra_'):
            guards(o,v,f,tag,span)
    return records
