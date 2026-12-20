"""Frequencies and small anatomical boundaries for the moving skin atlas.

Surface labels are carried by the common cage. Material operations have
no access to an actor's name, demographic labels, or a guide photograph.
"""
import cv2
import numpy as np
from base import ramp
from raster import sample
from surface_light import regions


def bands(rgb,labels,spacing):
    """Relative detail at physical scale with no DC or broad albedo term.

    With a linear illumination ramp on uniform skin this returns zero
    away from the border. Suppress edges wider than the pore band, sharp
    transitions, and segmentation boundaries before any interpolation.
    """
    a=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    def smooth(radius):
        return cv2.GaussianBlur(a,(0,0),max(.3,radius*spacing))
    fine,medium,base=smooth(.064),smooth(.24),smooth(.72)
    difference=(fine-medium)+.24*(medium-base)
    denom=np.maximum(base+14.,24.)
    residual=np.clip(difference/denom,-.079,.079)
    clear=2.
    if labels is not None:
        skin=(labels[:,:,0]>150)&(labels[:,:,1]<110)&(labels[:,:,2]<110)
        clear=cv2.distanceTransform(skin.astype('B'),cv2.DIST_L2,5)/spacing
    edges=cv2.GaussianBlur(np.abs(a-base)/denom,(0,0),.48*spacing)
    confidence=ramp(.34,1.9,clear)*ramp(.18,.055,edges)*ramp(.2,.8,base/denom)
    return np.dstack([residual,confidence]).astype('f')


def portrait(source,folder,meta,report,parts,origin,points,span,offset):
    from .camera_fit import original
    from .observations import rgb,checked
    from .project import Camera
    from .texture import prepare_panel
    data=report['reference']
    if (checked(source/'mask.png',source/'front.png')!=data['inputs']['mask']
            or checked(source/'front.png',source/'concept.png')!=data['inputs']['front']):
        raise ValueError('Different portrait detail source')
    o=original(folder,meta)
    o.cam=Camera(*data['evidence']['front']['camera'])
    image=rgb(source/'front.png')
    o.band=bands(image,rgb(source/'mask.png'),4*o.cam.scale)
    prepare_panel(o,image,parts,origin,points,span,offset,ref_roll=o.cam.roll)
    return o


def flanks(panels,span):
    """Keep only the fine band on the obliques near the nasal sidewall.

    The frontal photograph cannot resolve a grazing return. Use measured
    obliques, respecting their own visibility and scale. Never copy the
    colour (or the shadow of a nostril) as part of this step.
    """
    result=[]
    for key in ('left45','right45'):
        if key not in panels:
            continue
        o=panels[key]
        middle=(o.cam.project(np.array([[0.,-.55,.24]])*span)[0,:2]+.5)*4-.5
        spacing=4*o.cam.scale
        x,y=np.maximum(0,np.floor(middle-.67*span*spacing)).astype(int)
        u,v=np.ceil(middle+.67*span*spacing).astype(int)
        tile=o.rgb[y:v,x:u]
        if tile.size:
            band=bands(tile,None,spacing)
            # Discard high-contrast boundaries such as a hair or rim.
            band[:,:,1]*=ramp(.06,.029,abs(band[:,:,0]))
            result.append((o,band,np.float32([x,y])))
    return result


def detail(o,p,n,span):
    """Visible skin only. Exclude true pigment boundaries and shadow edges."""
    from .texture import projection
    xy,w=projection(o,p,n,span)
    x,y,z=p.T/span
    side=abs(x)
    selected=ramp(.12,.75,w)*ramp(.25,.78,n[:,2])*ramp(-.85,-.28,z)
    selected*=ramp(1.05,.72,side)*ramp(1.41,.84,y)*ramp(-1.6,-1.23,y)
    lid=ramp(.041,.20,abs(y))*ramp(.10,.35,side)+ramp(.36,.14,side)
    mouth=ramp(.56,.37,side)*ramp(.34,.17,abs(y+1.01))
    alar=ramp(.33,.22,side)*ramp(.145,.065,abs(y+.565))
    selected*=np.minimum(lid,1.)*(1.-np.maximum(mouth,.8*alar))
    band=sample(o.band,(xy+.5)*4-.5,cv2.INTER_CUBIC)
    signal=np.clip(band[:,0],-.065,.065)*np.clip(band[:,1],0.,1.)*selected
    area=ramp(.50,.29,side)*ramp(.30,.12,abs(y+.50))*ramp(-.18,.05,z)
    i=np.flatnonzero(area>.001)
    if not len(i):
        return signal
    mass=np.zeros(len(i),'f')
    donor=np.zeros_like(mass)
    for camera,tile,base in getattr(o,'flanks',()):
        xy,weight=projection(camera,p[i],n[i],span,detail_only=True)
        xy=(xy+.5)*4-.5-base
        weight*=np.all((xy>2)&(xy<np.array(tile.shape[1::-1])-3),axis=1)
        b=sample(tile,xy)
        weight*=b[:,1]
        donor+=b[:,0]*weight
        mass+=weight
    blend=area[i]*(1.-selected[i])*ramp(.04,.40,mass)
    signal[i]+=blend*donor/np.maximum(mass,1.e-6)
    return signal


def enhance(paint,signal,confidence):
    """Restore a bounded measured band, reducing gain on already sharp skin."""
    y=cv2.cvtColor(paint,cv2.COLOR_RGB2GRAY).astype('f')
    px=len(paint)/342.
    def smooth(a,r):
        return cv2.GaussianBlur(a,(0,0),r*px)
    # Compare local band energy before adding detail. Rely on whichever
    # observation resolves the surface best. Never synthesise white noise.
    local=(y-smooth(y,.23))/(smooth(y,.67)+14.)
    rms=np.sqrt(smooth(local*local,1.1))
    strength=ramp(.029,.011,rms)*ramp(.025,.35,confidence)
    amount=signal*strength
    # Remove residual offset caused by thresholding at a pigment edge.
    amount-=smooth(amount,.38)
    delta=np.clip(.96*amount,-.052,.052)
    for channel in range(3):
        plane=paint[:,:,channel]
        plane[:]=np.uint8(np.clip(np.rint(plane+(plane+14.)*delta),0,255))
    return dict(contributing=int(np.sum(abs(delta)>.001)),peakRelative=float(abs(delta).max()))


def glare(colour,reference):
    """Estimate an additive white reflection, leaving diffuse colour alone.

    A bright spot alone is ambiguous. In linear RGB a reflection pushes a
    skin sample towards white. Require both a luminance excess and a loss
    of saturation relative to the surrounding skin. No assumed skin hue.
    """
    from capture_light import linear,LUMA
    c=linear(colour)
    r=linear(reference)
    base=np.maximum(r@LUMA,.001)
    y=c@LUMA
    tint=r-base[:,:,None]
    chroma=np.sum(tint*tint,axis=2)
    diffuse=np.sum((c-y[:,:,None])*tint,axis=2)/np.maximum(chroma,1.e-7)
    extra=np.maximum(0.,np.minimum(y-base,y-base*diffuse))
    angle=np.linalg.norm((c-y[:,:,None])-diffuse[:,:,None]*tint,axis=2)
    trust=ramp(.1,.38,np.sqrt(chroma)/base)*ramp(.38,.09,angle/base)
    trust*=ramp(.08,.33,extra/base)
    removed=np.minimum(.75*extra,.60*y)
    # When a channel has clipped it contains too little chroma after
    # simple white subtraction. Reintroduce the measured local hue.
    diffuse=c-removed[:,:,None]
    tint_loss=ramp(.94,.58,(diffuse@LUMA)/np.maximum(y,.001))
    target=diffuse+tint_loss[:,:,None]*(r*((y-removed)/base)[:,:,None]-diffuse)
    restored=c+trust[:,:,None]*(target-c)
    return 255.*np.where(restored<.0031308,12.92*restored,
                         1.055*np.maximum(restored,0.)**(1/2.4)-.055)


def passages(paint,normal,micro=None):
    """Keep the pigment of a photographed hole off the alar wing.

    A hole can land on several different pieces of curved skin. Identify
    the real passage by topology. Estimate colour from the millimetres of
    visible skin on either side, leaving hair below the nose alone.
    """
    _,_,_,_,d,r,_=regions()
    y,x=np.where(r>.25)
    pitch=len(paint)/len(r)
    width=np.ptp(x)*pitch
    height=np.ptp(y)*pitch
    cx,cy=(x.max()+x.min())*.5*pitch,(y.max()+y.min())*.5*pitch
    x0=max(0,round(cx-width*1.25))
    x1=min(len(paint),round(cx+width*1.25))
    y0=max(0,round(cy-height*2.35))
    y1=min(len(paint),round(cy+height*1.12))
    yy,xx=np.mgrid[y0:y1,x0:x1].astype('f')
    at=np.stack([(xx+.5)/pitch-.5,(yy+.5)/pitch-.5],2)
    depth,rim=[cv2.remap(a,at,None,cv2.INTER_LINEAR) for a in (d,r)]
    box=np.s_[y0:y1,x0:x1]
    colour=paint[box].astype('f')
    n=normal[box].astype('f')/127.5-1.
    def g(a,mm):
        return cv2.GaussianBlur(a,(0,0),mm*len(paint)/342.)
    # Roughly one third of the width of the nose either side. Constrain
    # this selection to the roll and the skin above it, protecting the
    # philtrum, nostril sill and actual moustache below.
    u,v=abs(xx-cx)/width,(yy-cy)/height
    region=ramp(.015,.16,u)*ramp(1.02,.68,u)*ramp(-2.,-1.10,v)*ramp(.47,.11,v)
    distance=cv2.distanceTransform((rim<.3).astype('B'),cv2.DIST_L2,5)*342./len(paint)
    near=np.maximum(ramp(5.5,1.3,distance)*ramp(.71,.34,v),region)
    inside=np.maximum(ramp(.035,.18,depth),ramp(.15,.80,rim))
    if micro is not None:
        micro[box]*=1.-inside
    tones=[]
    local=g(colour,.38)
    for side in (-1,1):
        half=(xx-cx)*side>0
        # Infer the local reference independently on the two sides.
        ring=(u>.37)&(u<.91)&(v>-1.46)&(v<-.24)&(distance>3.5)&half
        tones.append(np.median(local[ring],axis=0))
    tone=tones[0]+ramp(-.2,.2,(xx-cx)/width)[:,:,None]*(tones[1]-tones[0])
    # A monotone tissue return belongs inside the fitted nasal passage.
    # Limit the effect on adjacent outer skin to supported dark remnants.
    luma=local@np.float32([.21,.72,.07])
    reference=tone@np.float32([.21,.72,.07])
    ratio=luma/np.maximum(reference,1.)
    excess=near*ramp(.90,.64,ratio)
    # A wider rejection mask than the filter radius prevents a dark
    # sample from leaking across its edge through the detail band.
    kernel=2*round(1.7*len(paint)/342.)+1
    support=g(cv2.dilate(excess,cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,(kernel,kernel))),.66)*ramp(.45,.12,v)
    keep=ramp(.71,.91,ratio)*(1.-inside)*ramp(.38,.09,v)
    ref=(g(colour*keep[:,:,None],3.)+.09*tone)/(g(keep,3.)+.09)[:,:,None]
    stain=ramp(.10,.74,support)*near*ramp(.34,.035,v)
    fine=(colour-g(colour,.20))*ramp(.62,.95,ratio)[:,:,None]
    return_skin=ref+np.clip(fine,-5.,5.)
    target=colour+stain[:,:,None]*(return_skin-colour)
    # A shallow coherent wedge on the adjoining nose wall can survive
    # the hard rejection. Only remove the low-band deficit with respect
    # to the local illumination. Keep the fine changes on that surface.
    # A thin misplaced edge is easy to miss in a broad exposure patch.
    # Require support in every channel. At a real freckle, preserve the
    # deviation from its own local mean instead of replacing its colour.
    outside=(1.-inside)*ramp(.45,.24,v)
    reference_skin=(g(target*outside[:,:,None],.65)+.03*tone)/(g(outside,.65)+.03)[:,:,None]
    relative=reference_skin/np.maximum(tone,1.)
    coherent=np.max(relative,axis=2)
    dark=(reference_skin@np.float32([.21,.72,.07]))/np.maximum(reference,1.)
    strength=region*ramp(1.02,.985,coherent)*ramp(.993,.945,dark)*outside
    bias=np.clip(tone-reference_skin,0.,tone*.20)
    target+=strength[:,:,None]*bias
    tip=ramp(.45,.19,u)*ramp(-2.2,-1.2,v)*ramp(-.16,-.51,v)
    reflected=glare(target,tone)
    target+=tip[:,:,None]*(reflected-target)
    detail=np.clip(fine,-4.,4.)
    base=tone*np.float32([.98,.935,.91])
    # Under flat illumination the passage still has real tissue colour.
    # Preserve a continuous falloff and a little local variation. The
    # renderer supplies the remaining light loss inside the aperture.
    depth_gain=np.maximum(0.,(depth-.08)/.92)**1.25
    soft=base*(1.-np.float32([.52,.62,.65])*depth_gain[:,:,None])
    soft+=detail*(1.-ramp(.01,.17,depth))[:,:,None]
    soft+=.13*np.clip(local-soft,-.51*tone,.42*tone)*ramp(.16,.47,depth)[:,:,None]
    target+=inside[:,:,None]*(soft-target)
    paint[box]=np.uint8(np.clip(np.rint(target),0,255))
    # A duplicate normal edge can cast its own shadow after the colour
    # edge is gone. Keep the low-frequency relief of the real geometry.
    mask=np.maximum.reduce((inside,stain,strength))
    n[:,:,:2]*=1.-.94*mask[:,:,None]
    n/=np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1.e-6)
    changed=mask>.001
    normal[box][changed]=np.uint8(np.clip(np.rint(127.5*(n[changed]+1)),0,255))
    return dict(passageTexels=int((inside>.5).sum()),
                correctedOuterTexels=int(((excess>.5)&(inside<.5)).sum()))


def temporal_return(paint,normal):
    """Reduce a photographic second roll on the scalp behind each ear.

    Under the helix, multiple cameras may see the same occlusion. Use
    nearby scalp only for the low band. Exclude sideburns and keep the
    detail and pigment of the free edge itself.
    """
    ear=regions()[6]
    h=len(paint)
    scale=h/len(ear)
    kernel=h/342.
    def blur(a,s):
        return cv2.GaussianBlur(a,(0,0),s*kernel)
    changes=[]
    for sign in (-1,1):
        y,x=np.where((ear>.42)&((np.arange(len(ear))-.5*len(ear))*sign>0))
        y0,y1=round((y.min()-55)*scale),round((y.max()+55)*scale)
        x0,x1=round((x.min()-50)*scale),round((x.max()+50)*scale)
        box=np.s_[y0:y1,x0:x1]
        yy,xx=np.mgrid[y0:y1,x0:x1].astype('f')
        at=np.stack([(xx+.5)/scale-.5,(yy+.5)/scale-.5],2)
        a=cv2.remap(ear,at,None,cv2.INTER_LINEAR)
        core=a>.42
        distance=(cv2.distanceTransform((~core).astype('B'),cv2.DIST_L2,5)
                  -cv2.distanceTransform(core.astype('B'),cv2.DIST_L2,5))/kernel
        cx,cy=np.mean(xx[core]),np.mean(yy[core])
        u=sign*(xx-cx)/np.ptp(xx[core])
        v=(yy-cy)/np.ptp(yy[core])
        # Protect the actual concha and the sideburn edge. Neither is a
        # reliable colour source for the skull immediately behind the ear.
        tips=ramp(.21,.41,abs(v))
        scalp=ramp(-.82,-.52,u)
        zone=ramp(17.,8.,distance)*ramp(-2.8-3.1*tips,1.1-3.1*tips,distance)
        zone*=scalp*np.maximum(tips,ramp(-.13,.4,u))
        rgb=paint[box].astype('f')
        # Work in the low band. Bound contributions of the projected
        # shadow with the local skin median on this side of the head.
        tone=np.median(rgb[(distance>10)&(distance<16)&(u>0.)],axis=0)
        low=blur(rgb,.36)
        lum=low@np.float32([.21,.72,.07])
        ref=tone@np.float32([.21,.72,.07])
        trust=ramp(.68,.92,lum/max(ref,1.))*ramp(1.48,1.19,lum/max(ref,1.))
        trust*=ramp(3.,9.,distance)*scalp
        mass=blur(trust,5.)
        target=(blur(rgb*trust[:,:,None],5.)+.04*tone)/(mass+.04)[:,:,None]
        error=np.max(abs(low-target),axis=2)/np.maximum(16.,ref)
        strength=zone*ramp(.025,.12,blur(error,.75))
        # Correct contiguous folds. Keep the high band on the receiving skin.
        lift=np.clip(target-low,-.32*tone,.38*tone)
        paint[box]=np.uint8(np.clip(np.rint(rgb+strength[:,:,None]*lift),0,255))
        slope=normal[box][:,:,:2]
        slope[:]=np.uint8(np.rint(slope+strength[:,:,None]*(128.-slope)))
        changes.append(int((strength>.1).sum()))
    return changes
