"""Estimate broad upper-lip colour from the most even registered views.

The frontal image preserves pores, small marks and the oriented follicles.
The multi-angle projection and retexture give independent estimates of
the broad shadow below the nose. Work on the skin side of the measured
vermilion and cavity boundaries, then carry the estimate through animation.
"""
import cv2,numpy as np
from base import ramp
from raster import read,raster,interp,sample
from articulation import normalised
from observations import SAMPLES


def smooth_colour(rgb,w,sigma):
    def blur(a):
        return cv2.GaussianBlur(a.astype('f'),(0,0),sigma)
    mass=blur(w)
    return blur(rgb*w[:,:,None])/np.maximum(.001,mass[:,:,None]),mass


def skin_support(fit,h,n):
    from base import catmull,subset
    from conform import islands
    from nasal import cavity
    v,uv,ns,_,_,tri,indices=h.frame()
    pos=normalised(fit,v)
    wet=normalised(fit,fit.v)[474]
    x,y,z=(pos-wet).T
    region=(np.abs(x)<53.)&(y>-.5)&(y<52.)&(z>-28.)
    if not np.any(region):return
    coords=uv*[1,-1]*n+[0,n]-.5
    i,j=np.int32(np.floor(coords[region].min(0)-15)).clip(0,n)
    r,b=np.int32(np.ceil(coords[region].max(0)+15)).clip(0,n)
    q,bar,_=raster(np.c_[coords-[i,j],np.ones(len(v))],tri,r-i,b-j)
    ok=q>=0
    f,ft,tag=islands()
    ids,_,quad,_=subset(f,ft,tag==0)
    d=catmull(len(ids),quad)[0]@cavity(len(fit.v))[ids]
    P=interp(np.c_[pos,ns,d[indices]],tri,q[ok],bar[ok])
    x,y,z,_,_,nz,depth=P.T
    mouth=fit.studies['neutral']['mouth']
    if not np.isfinite(mouth['width']) or mouth['width']<=0:return
    u=(x-.5*(mouth['left']+mouth['right']))/(.5*mouth['width'])
    height=np.interp(u,SAMPLES,mouth['lips'][0])
    rel=y-height
    above=y-normalised(fit,fit.v[7086])[1]
    near=ramp(-23.,-9.,z-wet[2])*ramp(-.15,.42,nz)*ramp(.25,.042,depth)
    near*=ramp(-.4,1.56,rel)*ramp(25.,10.,above)*ramp(51.,37.,abs(x))
    use=ramp(34.,16.,abs(x))*ramp(17.,4.,above)*ramp(.07,2.1,rel)
    ref=(abs(x)>17.)&(abs(x)<36.)&(rel>4.)&(above<6.)&(near>.86)
    weight=np.zeros_like(q,dtype='f')
    weight[ok]=near
    return np.s_[j:b,i:r],ok,weight,ref,use


def apply(fit,h,skin):
    src=fit.d/'scan'
    if not (src/'projection.jpg').is_file():return
    sample_area=skin_support(fit,h,len(skin))
    if sample_area is None:return
    box,ok,w,ref,amount=sample_area
    if ref.sum()<80:return
    def tile(f):
        image=read(src/f)
        if len(image)!=len(skin):image=cv2.resize(image,(len(skin),)*2,interpolation=cv2.INTER_LINEAR)
        return image[box].astype('f')
    base=skin[box]
    support=w*ramp(18.,65.,base[:,:,0])
    def low(rgb,weight):return smooth_colour(rgb,weight,len(skin)/3072.*13.2)
    current,mass=low(base,support)
    tone=np.percentile(current[ok][ref],60,axis=0)
    sums=np.zeros_like(current)
    total=np.zeros_like(w)
    for file,confidence,strength in [('projection.jpg','confidence.png',1.),('retexture.jpg','retexture-confidence.png',.64)]:
        if not (src/file).is_file() or not (src/confidence).is_file():continue
        camera=tile(file)
        trust=tile(confidence)[:,:,1]/255.
        weights=w*trust*ramp(37.,94.,camera[:,:,0])*ramp(2.,21.,camera[:,:,0]-camera[:,:,2])
        observed,size=low(camera,weights)
        mask=ref&(size[ok]>.38)
        if mask.sum()<80:continue
        shared=np.percentile(observed[ok][mask],60,axis=0)
        observed*=np.clip(tone/np.maximum(shared,24.),.68,1.36)
        gate=ramp(.09,.47,size)*strength
        sums+=observed*gate[:,:,None]
        total+=gate
    goal=sums/np.maximum(.001,total[:,:,None])
    delta=goal-current
    band=delta@np.float32([.299,.587,.114])
    dye=delta-band[:,:,None]
    shift=np.clip(band,-27.,29.)[:,:,None]+.75*np.clip(dye,-12.,12.)
    gain=amount*w[ok]*ramp(.16,.42,mass[ok])*ramp(.16,.84,total[ok])
    base[ok]+=(.94*gain[:,None])*shift[ok]


class NeutralBand:
    """Filter only a valid skin band outside the moving upper lip."""
    def __init__(self,path,uv):
        self.rgb=None
        if not path.is_file():return
        image=read(path).astype('f')
        self.rgb=sample(image,uv*image.shape[1::-1]-.5)

    def transfer(self,tone,ok,visible,distance,u,top):
        if self.rgb is None:return
        # The weights also exclude any oral texel rolling out of the lip
        # or carrying the opposing side of the mouth through the wet line.
        outside=ramp(-.17,-2.16,distance)*ramp(1.03,.68,abs(u))
        outside*=ramp(.06,.68,visible)*top
        gate=np.zeros(ok.shape,'f')
        gate[ok]=outside
        if gate.sum()<50:return
        delta=np.zeros((*ok.shape,3),'f')
        delta[ok]=self.rgb-tone
        smooth,valid=smooth_colour(delta,gate,18.)
        strength=.87*outside*ramp(.06,.65,valid[ok])
        tone+=strength[:,None]*np.clip(smooth[ok],-34.,34.)


def exposure(rgb):
    linear=((rgb.astype('f')+14.025)/269.025)**2.4
    return np.log2(linear@np.float32([.2126,.7152,.0722]))


def mouth_axis(distance):
    """Signed side of the curved lip. Keep the centre at zero exposure."""
    n=distance.shape[1]
    x=np.arange(n,dtype='f')+.5-n/2.
    core=np.any(distance==0,axis=0)
    span=np.max(abs(x[core]),initial=1.)
    return np.sin(np.clip(x/span,-1.,1.)*(np.pi/2.))


def lateral_ev(pixels,reference,distance):
    """Estimate one side-to-side light term, never a new lip colour.

    Compare *differences from the same UVs* on the neutral skin. A natural
    asymmetric mark already present there cancels out. Demand the same
    direction from both the lip and a separate strip of neighbouring skin.
    Compare exactly the covered samples at full resolution. Excluding
    samples with a *large* difference biases the result where a moving
    edge exposes bright or dark skin predominantly on one side.
    """
    diff=exposure(reference)-exposure(pixels[:,:,:3])
    axis=mouth_axis(distance)
    valid=pixels[:,:,3]>127
    paired=valid&valid[:,::-1]
    side=(axis>.35)&(axis<.98)
    bias=.5*(diff-diff[:,::-1])
    votes=[]
    for zone in (distance==0,(distance>3.)&(distance<13.)):
        sample=side&zone&zone[:,::-1]
        keep=sample&paired
        if keep.sum()<max(24,sample.sum()*.4):
            return 0.
        values=bias[keep]/np.broadcast_to(axis,diff.shape)[keep]
        # A local crease, highlight or small mark cannot establish slope.
        lo,hi=np.percentile(values,[33,67])
        if lo<=0<=hi:
            return 0.
        votes.append(float(np.median(values)))
    if votes[0]*votes[1]<=0:return 0.
    return min(votes,key=abs)


def common_ev(votes):
    """Require a two-thirds majority across poses, then cap each pose."""
    votes=np.asarray(votes,dtype='f')
    signs=np.sign(votes)
    if abs(signs.sum())<len(signs)*2/3:return np.zeros_like(votes,dtype='f')
    centre=np.median(votes)
    bound=min(.5,abs(centre))
    values=np.clip(votes*np.sign(centre),0.,bound)
    return np.sign(centre)*values*ramp(.08,.2,values)


def balance_tile(pixels,reference,outside,protected=None,core_gain=None):
    """Keep broad *skin* exposure consistent across measured mouth actions.

    The mouth atlas intentionally extends onto the cheek. Projecting each
    photograph there at full strength reintroduces the light on the source
    chin. Use an area average outside the lip, in the same UV positions as
    the finished skin. Retain the high band and all coverage and normals.
    """
    from surface_light import apply_gain, smooth
    n=len(reference)
    sample=cv2.resize(pixels,(n,n),interpolation=cv2.INTER_AREA).astype('f')
    coverage=sample[:,:,3]/255.
    # An extreme individual sample cannot set the exposure of its neighbours.
    # Average in stops so dark and light skin have the same attenuation.
    diff=exposure(reference)-exposure(sample[:,:,:3])
    valid=outside*ramp(.16,.55,coverage)*ramp(2.,1.,abs(diff))
    sigma=n/32.
    # A pore or isolated mark can survive area resampling on a small
    # atlas. A median changes its vote only, never the detailed texels.
    robust=cv2.medianBlur(diff,3)
    diff=np.where(cv2.erode(valid,np.ones((3,3),'B'))>.5,robust,diff)
    weight=smooth(valid,sigma)
    estimate=smooth(diff*valid,sigma)/np.maximum(weight,.001)
    # A stop is a factor of two in exposure. Do not recover extreme black
    # texels or transfer the sharp edge of a wrinkle, pore or shadow.
    gain=np.clip(estimate,-1.,1.)*ramp(.04,.21,abs(estimate))
    gain*=outside*ramp(.06,.42,weight)
    amount=cv2.resize(gain,(len(pixels),)*2,interpolation=cv2.INTER_LINEAR)
    if protected is not None:amount[protected]=0.
    if core_gain is not None:amount+=core_gain
    amount[pixels[:,:,3]==0]=0.
    apply_gain(pixels[:,:,:3],amount)
    return float(np.max(abs(amount)))


def balance_atlas(atlas,skin,rect):
    """Eight broad pose tiles. The speech strip already stops at the lip."""
    from surface_light import lip_distance
    width=atlas.shape[1]//4
    if atlas.shape[1]!=4*width or atlas.shape[0] not in (2*width,5*width//2):
        raise ValueError('Expected eight primary mouth tiles')
    def at(a,step):
        y,x=(np.indices((step,step),dtype='f')+.5)/step
        u,v=x*rect[2]+rect[0],y*rect[3]+rect[1]
        return cv2.remap(a,u*a.shape[1]-.5,v*a.shape[0]-.5,cv2.INTER_LINEAR)
    reference=at(skin,width//4).astype('f')
    coarse=at(lip_distance(),width//4)
    distance=at(lip_distance(),width)
    outside=ramp(.8,5.,coarse)
    shoulder=(1.-ramp(.8,5.,distance))*mouth_axis(distance)
    tiles=[atlas[b:b+width,a:a+width] for b in (0,width) for a in range(0,4*width,width)]
    neutral=at(skin,width)
    votes=[lateral_ev(tile,neutral,distance) for tile in tiles]
    return [balance_tile(tile,reference,outside,distance==0,shoulder*ev)
            for tile,ev in zip(tiles,common_ev(votes))]

