"""Short filament evidence on a photograph resampled at a common pitch."""
import cv2
import numpy as np
from base import ramp
from hair_orientation import gradients,line,blur

PITCH=4.5  # pixels per nominal millimetre in the pupil frame
CORE=.35
RIDGE=1.7  # half-width of the transverse test in registered pixels
SCALES=(.68,1.26)  # Gaussian widths used to estimate local direction


def ridges(signal,flow):
    """Require two flanks and persistence along the fibre, in either polarity.

    A single shadow boundary has only one flank. Isotropic grain can have
    two, but does not usually continue along the structure tensor direction.
    Return dark and bright ridge density separately in local log contrast.
    """
    direction=line(flow).astype('f')
    normal=np.stack([direction[:,:,1],-direction[:,:,0]],axis=2)
    y,x=np.indices(signal.shape,dtype='f')
    def at(im,k,axis):
        return cv2.remap(im,x+k*axis[:,:,0],y+k*axis[:,:,1],cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    s=blur(signal,.48)
    l,r=at(s,-RIDGE,normal),at(s,RIDGE,normal)
    def density(a,b):
        center=np.maximum(0.,np.minimum(a,b))
        run=.5*(at(center,1.75,direction)+at(center,-1.75,direction))
        return blur(np.minimum(18.,np.minimum(center,run+1.)),6.)
    return density(l-s,r-s),density(s-l,s-r)


def continuation(z,flow):
    """Test longitudinal persistence independently of the central pixel.

    Compare paired samples across the local tangent at a ridge width
    and at one mm. A memoryless process with the near correlation r
    would retain r**(far/near) of the variance. Anisotropically blurred
    noise falls off faster. A persistent shaft can carry detail farther.
    """
    axis=line(flow)
    y,x=np.indices(z.shape,dtype='f')
    def pair(lag):
        def tap(h):
            return cv2.remap(z,x+h*axis[:,:,0],y+h*axis[:,:,1],
                             cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        return tap(-.5*lag)*tap(.5*lag)
    near,far=pair(RIDGE),pair(PITCH)
    def test(loc):
        variance=max(.01,np.mean(z[loc]**2))
        r=np.clip(np.mean(near[loc])/variance,0.,1.)
        return np.mean(far[loc])>variance*r**(PITCH/RIDGE)
    return test


def normalized(residual,radius=6.):
    power=blur(residual*residual,radius)
    return np.clip(residual/np.sqrt(power+.01),-5.,5.)


def sparse_strokes(values,area):
    """Are there quiet gaps among the individual filaments?

    Compare the fourth moment to Gaussian noise. Two nominal standard
    errors with an independent sample per 2x2 footprint is a heuristic.
    Never attribute more samples to the source than the smaller grid.
    """
    count=min(len(values),area)
    if not count:return False
    v=values-values.mean()
    threshold=3.+2.*np.sqrt(24.*4./count)
    return np.mean(v**4)>threshold*np.mean(v*v)**2


def native_support(source,labels):
    """Check sparsity before pupil registration, in the same physical area.

    Sampling a highlight between input pixels can change its local
    variance. Transfer only the discrete patch memberships to the camera.
    The texture samples themselves stay on their original grid.
    """
    rgb,axes,offset=source
    scale=np.linalg.norm(axes[0])
    corners=np.array([[0,0],[0,1],[1,0],[1,1]])*labels.shape[::-1]@axes+offset
    pad=4.*6.*scale
    x,y=np.maximum(0,np.floor(corners.min(0)-pad)).astype(int)
    u,v=np.minimum(rgb.shape[1::-1],np.ceil(corners.max(0)+pad)).astype(int)
    if u<=x or v<=y:return lambda i,n:False
    region=cv2.warpAffine(labels.astype('f'),np.c_[axes.T,offset-[x,y]],(u-x,v-y),
                          flags=cv2.INTER_NEAREST)
    gray=cv2.cvtColor(rgb[y:v,x:u],cv2.COLOR_RGB2GRAY).astype('f')
    signal=np.log(12.+gray)*100.
    z=normalized(signal-blur(signal,.8*scale),6.*scale)
    return lambda i,n:sparse_strokes(z[region==i],n)


def filament_contrast(sample,sampling=1.):
    """Reject oriented grain without evidence of discrete strands.

    Compare signed local contrast in the photograph *before* log gain.
    Log gain alone puts a long dark tail on an ordinary bright highlight.
    Thin, separated strokes can give either sign of skew. Densely packed
    dark and bright ridges can also have a flatter distribution than noise.

    Use a Jarque-Bera score with the same conservative 2x2 footprint as
    sparse_strokes. The two-moment 1% reference is a guard against false
    attachments. Spatial samples remain correlated.
    """
    count=len(sample)*min(1.,sampling)/4.
    if not count:return False
    delta=sample.astype(float)-np.mean(sample,dtype=float)
    power=np.mean(delta*delta)
    if not np.isfinite(power) or power<=0.:return False
    standardized=delta/np.sqrt(power)
    skew=np.mean(standardized**3)
    excess=np.mean(standardized**4)-3.
    return count*(skew**2/6.+excess**2/24.)>-2.*np.log(.01)


def filter_grain(labels,field,supported,contrast,sampling):
    """Veto noise without growing the existing footprint.

    Two small pieces of one patch may separate at the core threshold.
    Pool only inconclusive cores that touch at half height. Each must
    already have passed the original direction and shape checks. Never
    use a confirmed beard to rescue unrelated texture beside it.
    """
    weak=np.zeros_like(supported)
    for i in np.flatnonzero(supported):
        weak[i]=not filament_contrast(contrast[labels==i],sampling)
    supported[weak]=False
    if weak.sum()<2:return
    uncertain=weak[labels]
    bridge=(field>CORE*.5)&((labels==0)|uncertain)
    groups=cv2.connectedComponents(bridge.astype('B'))[1][uncertain]
    ids=labels[uncertain]
    values=contrast[uncertain]
    for group in np.unique(groups):
        keep=groups==group
        parts=np.unique(ids[keep])
        if len(parts)>1 and filament_contrast(values[keep],sampling):
            supported[parts]=True


def patches(field,safe,*,residual=None,flow=None,source=None,contrast=None):
    """Retain local groups with a two-dimensional core and a soft fringe."""
    field=blur(field*safe,3.)*safe
    core=(field>CORE).astype('B')
    n,labels,stats,_=cv2.connectedComponentsWithStats(core)
    # A loose crease or two hairs cannot define a growth region. Resolve
    # a patch several hair lengths across, including a 3 mm wide interior.
    interior=cv2.distanceTransform(core,cv2.DIST_L2,5)>1.5*PITCH
    supported=np.bincount(labels[interior],minlength=n)>0
    supported&=stats[:,4]>=np.pi*(3.*PITCH)**2
    supported[0]=False
    if residual is not None and supported.any():
        # A highlight can give aligned skin texture the contrast and
        # direction of stubble. Look for sparse individual strokes amid
        # quieter gaps within the candidate. Divide out the local gain
        # before pooling so an illumination gradient cannot create tails.
        z=normalized(residual)
        native=None
        # A dense mat of longer fibres has no quiet gaps. Require a
        # majority of strong long-hair evidence over the patch radius
        # before accepting that explanation for a smooth distribution.
        dense=blur(field,3.*PITCH)>.5 if flow is not None else None
        persists=continuation(z,flow) if dense is not None and dense.any() else None
        for i in np.flatnonzero(supported):
            loc=labels==i
            if persists and np.any(dense&loc):
                supported[i]=persists(loc)
                continue
            area=stats[i,cv2.CC_STAT_AREA]
            supported[i]=sparse_strokes(z[loc],area)
            if supported[i] and source is not None:
                if native is None:native=native_support(source,labels)
                supported[i]=native(i,area)
        if contrast is not None:filter_grain(labels,field,supported,*contrast)
    group=supported[labels]
    if not group.any():return np.zeros_like(field),0
    outside=cv2.distanceTransform((~group).astype('B'),cv2.DIST_L2,5)/PITCH
    return field*ramp(3.,.5,outside),int(supported.sum())


def short_growth(signal,flow,density,safe,bare,gray,source,contrast_test):
    """Look for repeated short strokes at a finer lag than the long hairs.

    Compare residuals along and across the *same* local axis. Stipple
    has energy in both directions. A deep crease has direction but
    usually lacks the repeating bright and dark pairs of a hair field.
    """
    fine=signal-blur(signal,.8)
    axis=line(flow)
    y,x=np.indices(safe.shape,dtype='f')
    def along(direction):
        def tap(k):
            return cv2.remap(fine,x+k*direction[:,:,0],y+k*direction[:,:,1],
                             cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        # A little under a third of a mm along each half of a shaft.
        return .5*(tap(-1.3)+tap(1.3))
    across=np.stack([axis[:,:,1],-axis[:,:,0]],axis=-1)
    difference=along(axis)-along(across)
    contrast=blur(fine*difference,6.)/(blur(fine*fine,6.)+.1)
    rms=np.sqrt(blur(fine*fine,2.))
    # Require twice the local noise power before assigning any weight.
    # A flat reference still has a one percent log-contrast floor.
    ratio=rms/max(1.,np.median(rms[bare]))
    repeat=density/max(.21,np.median(density[bare]))
    signal=ramp(np.sqrt(2.),2.,ratio)*ramp(1.05,1.6,repeat)*ramp(.2,.4,contrast)
    # At high contrast, resampling gives adjacent fine residuals very
    # different variances depending on subpixel phase. Even a smooth
    # specular patch can then have the long tails of sparse stubble.
    # Check the camera samples too. On a derived plate where the source
    # grid is unavailable use only the bandwidth of the direction field.
    details=fine if source is not None else blur(gray,SCALES[0])-blur(gray,SCALES[1])
    group,count=patches(signal,safe,residual=details,source=source,contrast=contrast_test)
    if not count:return group
    # The patch test sees several neighbours. Avoid borrowing them just
    # outside the edge of a narrow moustache or isolated sideburn.
    return group*blur((ratio>np.sqrt(2.)).astype('f'),2.)


def root_support(field,length,density,signal,bare):
    """Localise roots on the dense side of a transition.

    The centreline detector integrates over several adjacent hairs.
    At a sharp border a lock extends past its own roots, so planting
    the smoothed field everywhere adds a second fringe. Look across
    the local edge, never along a fixed image axis. A photograph can
    supply a light or a dark edge. Either needs a corresponding fall
    in repeated ridges. Isolated short stubble is left alone.
    """
    if not length.any() or not bare.any():return field
    field=field.astype('f',copy=False)
    y,x=np.indices(field.shape,dtype='f')
    dy,dx=np.gradient(blur(field,6.))
    radius=2.*PITCH
    scale=radius/np.maximum(1.e-6,np.hypot(dx,dy))
    def at(im,side):
        return cv2.remap(im,x+side*dx*scale,y+side*dy*scale,cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    mass=blur(field,PITCH)
    dense=ramp(.4,.6,at(mass,1.))*ramp(.4,.1,at(mass,-1.))
    w=2*round(radius)+1
    nearby=cv2.dilate(length.astype('f'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(w,w)))
    dense*=ramp(0.,.2,nearby)
    inner,outer=at(density,1.),at(density,-1.)
    floor=max(.21,float(np.median(density[bare])))
    paired=ramp(1./3.,2./3.,(inner-outer)/np.maximum(floor,inner))*ramp(floor,2.*floor,inner)
    if not np.any(paired*dense):return field
    # Estimate the fraction of growth in a one mm neighbourhood.
    # Above a clear exposure step use the local geometric mean. If the
    # hair matches the skin in value use the paired ridge counts alone.
    local=blur(signal,PITCH)
    high,low=at(local,1.),at(local,-1.)
    contrast=ramp(6.,21.,abs(high-low))
    a,b,c=(np.exp(v*.01) for v in (high,low,local))
    colour=(c-b)*np.sign(a-b)/np.maximum(1.,abs(a-b))
    texture=(density-outer)/np.maximum(.04,inner-outer)
    occupied=ramp(.5,.75,contrast*colour+(1.-contrast)*texture)
    taper=blur(dense*paired*(1.-occupied),1.)
    return field*(1.-np.clip(taper,0.,1.))


def texture(rgb,safe,bare,ref,*,floor=None,source=None,length_cap=1.):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    signal=np.log(12.+gray)*100.
    # Measure structured noise on bare skin at the same effective contrast.
    flow=gradients(signal,safe|bare,scales=SCALES,noise=2.)
    dark,light=ridges(signal,flow)
    coherence=blur(np.linalg.norm(flow,axis=2),6.)
    power=coherence*(dark+light)
    # Paired ridges distinguish a field of highlights and shadows from
    # a lone wrinkle. Calibrate above the local cheek's oriented texture.
    calibrated=floor is None
    if calibrated:floor=max(.48,float(np.percentile(power[bare],90))*1.25)
    density=np.minimum(dark,light)
    repeat=ramp(.43,.97,density)
    oriented=ramp(floor,2.*floor,power)*repeat
    exposure=(blur(gray,7.)+12.)/(ref+12.)
    shade=ramp(.86,.5,exposure)
    # A dense mat obscures some of its own edges. Its lower anisotropy
    # is credible only where repeated fine ridges persist in both signs.
    mat=shade*ramp(1.3,3.8,dark+light)*ramp(.085,.245,coherence)*repeat
    # Use the same width as the transverse test in ridges().
    sampling=abs(np.linalg.det(source[1])) if source is not None else 1.
    contrast=(normalized(gray-blur(gray,RIDGE)),sampling) if calibrated else None
    field,count=patches(np.maximum(oriented,mat),safe,
                        residual=signal-blur(signal,.8) if calibrated else None,flow=flow,contrast=contrast)
    # Estimate loose length independently of the colour of the person.
    # Long, coherent ridges over a broad patch can carry more loose ends.
    fullness=blur(field,14.)
    # A dense side view of stubble can look like a patch of long hairs.
    # Respect the corroborated length *before* estimating a fringe.
    long=np.minimum(ramp(.34,.83,fullness),length_cap)
    # Extra evidence can add short, sparse roots but cannot lengthen
    # them. Only calibrated plates with a cheek can make this comparison.
    if calibrated:
        short=short_growth(signal,flow,density,safe,bare,gray,source,contrast)
        if short.any():
            count=cv2.connectedComponents(((field>CORE)|(short>CORE)).astype('B'))[0]-1
            field=np.maximum(field,.4*short)
        field=root_support(field,long,density,signal,bare)
    bright=ramp(.91,1.12,exposure)
    # Use the local residual to catch the occasional silver filament in
    # a dark region. The same exposure reference is used on both sides.
    grain=gray-blur(gray,3.2)
    silver=np.maximum(bright,ramp(9.,36.,grain))
    return dict(flow=flow,weight=field,length=long,silver=silver,
                components=count,noise=round(floor,4))
