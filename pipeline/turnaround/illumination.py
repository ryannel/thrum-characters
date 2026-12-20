"""Remove a measured lateral light bias from a portrait before conditioning.

This is a low-band exposure correction. Opposite patches estimate gain only.
All colours, features and high frequencies stay on their original side.
No image is saved over an original, and the result needs its own light check.
"""
import json

import cv2
import numpy as np

from base import ramp
from capture_light import LUMA, linear, paired


def two_sided(signal, weight, sigma):
    """Estimate side difference without using eyes, holes or background."""
    def blur(a):
        return cv2.GaussianBlur(a,(0,0),sigma)
    mass=blur(weight)
    w=weight if signal.ndim==2 else weight[:,:,None]
    lo=blur(signal*w)/np.maximum(mass if signal.ndim==2 else mass[:,:,None],1.e-5)
    return lo, mass


def gain_field(rgb,points,labels):
    """Log2 light correction on a canonical frontal sensor, in pupil spans."""
    p=np.asarray(points,dtype=float)[:,:2]
    h,w=rgb.shape[:2]
    if labels.shape!=rgb.shape:
        raise ValueError('Different segmentation dimensions')
    left,right=p[[33,133]].mean(0),p[[263,362]].mean(0)
    mid=(left+right)*.5
    x=right-left
    y=np.array([-x[1],x[0]])
    axes=np.stack([x,y],1)
    local=(p-mid)@np.linalg.inv(axes.T)
    # Work in a level frame. Centre the match on the nose and the true
    # mouth midline, so slight head rotation does not straddle either ala.
    rows=local[[10,9,168,6,5,4,2,0,17,152]]
    rows=rows[np.argsort(rows[:,1])]
    def middle(u):
        return np.interp(u,rows[:,1],np.clip(rows[:,0],-.15,.15)).astype('f')
    resolution=160
    b,a=np.mgrid[-2:2.5:1/resolution,-2:2:1/resolution].astype('f')
    a+=.5/resolution
    site=(np.stack([a+middle(b),b],2)@axes.T+mid).astype('f')
    def at(im):
        return cv2.remap(im,site,None,cv2.INTER_LINEAR)
    colour=linear(at(rgb))
    l=colour@LUMA
    mask=at(labels)
    support=(mask[:,:,0]>150)&(mask[:,:,1]<110)&(mask[:,:,2]<110)
    # Light is multiplicative. A pigment change rarely agrees in every
    # channel. Test chromaticity and exclude the darkest cavity interiors.
    paired_sites=support&support[:,::-1]
    if paired_sites.sum()<.5*resolution**2:
        raise ValueError('Insufficient opposite skin samples')
    delta=np.log2((l[:,::-1]+.0001)/(l+.0001))
    diff=np.log2((colour[:,::-1]+.0001)/(colour+.0001))
    medium=np.median(l[paired_sites])
    weight=paired_sites*ramp(.07,.38,np.minimum(l,l[:,::-1])/max(.001,medium))
    weight*=ramp(1.75,.65,np.ptp(diff,axis=2))
    # A warm bounce on one side and cool fill on the other can leave
    # equal luminance but very different skin. Only broad, well-supported
    # patches can estimate the colour of the light.
    field=np.clip(delta,-2.,2.)
    broad,mass=two_sided(field,weight,.205*resolution)
    cast,_=two_sided(np.clip(diff-delta[:,:,None],-.65,.65),weight,.205*resolution)
    local,m=two_sided(field,weight,.058*resolution)
    bridge=ramp(.47,.25,abs(a))*ramp(-.19,.08,b)*ramp(.82,.55,b)
    # A small offset is preferred to an inverted shadow. The broad term
    # must be supported by multiple patches before it reaches a feature.
    fine=bridge*ramp(.1,.55,m)
    estimate=broad*ramp(.02,.20,mass)*(1.-fine)+local*fine
    gain=.5*(estimate[:,:,None]+cast*ramp(.02,.20,mass)[:,:,None])
    # Never create a line at the edges of the canonical fitting window.
    gain*=(ramp(2.,1.45,abs(a))*ramp(-2.,-1.6,b)*ramp(2.5,1.9,b))[:,:,None]
    # Interpolate this gain field back, never RGB. Protect the exact
    # backdrop and feather the border within the skin silhouette.
    yy,xx=np.mgrid[:h,:w].astype('f')
    xx-=mid[0]
    yy-=mid[1]
    v=(xx*y[0]+yy*y[1])/np.dot(y,y)
    u=(xx*x[0]+yy*x[1])/np.dot(x,x)-middle(v)
    xy=np.stack([(u+2)*resolution-.5,(v+2)*resolution],2).astype('f')
    result=cv2.remap(gain.astype('f'),xy,None,cv2.INTER_LINEAR)
    fg=(labels.max(2)>120).astype('uint8')
    inside=cv2.distanceTransform(fg,cv2.DIST_L2,5)
    return result*ramp(.0,.065,inside/np.linalg.norm(x))[:,:,None]


def sidewall(rgb,points,labels,record):
    """Estimate a coherent cast beside a wing relative to adjacent skin.

    Limit the correction to the outer side of the nose. Work in a local
    cheek frame so the protected inner aperture follows width and roll.
    """
    p=np.asarray(points,dtype=float)[:,:2]
    axis=p[[263,362]].mean(0)-p[[33,133]].mean(0)
    span=np.linalg.norm(axis)
    down=np.array([-axis[1],axis[0]])
    out=rgb.copy()
    for i,site in enumerate((129,358)):
        strength=ramp(.12,.48,record['wingEV'][i])
        if strength<=0:
            continue
        x,y=np.rint(p[site]).astype(int)
        reach=round(span*.59)
        frame=np.s_[max(0,y-reach):y+reach,max(0,x-reach):x+reach]
        c=linear(rgb[frame])
        mask=labels[frame]
        b,a=np.mgrid[:c.shape[0],:c.shape[1]].astype('f')
        a+=max(0,x-reach)-p[site,0]
        b+=max(0,y-reach)-p[site,1]
        u=(a*axis[0]+b*axis[1])*(1 if i else -1)/(span*span)
        v=(a*down[0]+b*down[1])/(span*span)
        l=c@LUMA
        # A small cheek patch clear of the beard is a local photometer.
        area=(u>.115)&(u<.285)&(v>-.185)&(v<.005)&(mask[:,:,0]>150)
        if area.sum()<12:
            continue
        tone=np.median(c[area],axis=0)
        reference=tone@LUMA
        if reference<.002:
            continue
        exposure=np.log2(np.maximum(l/reference,.01))
        support=ramp(-3.2,-1.7,exposure)*(mask[:,:,0]>150)*(mask[:,:,1]<110)
        support*=ramp(-.105,-.045,u)*ramp(.155,.065,v)
        coarse,mass=two_sided(exposure,support,.036*span)
        inside=ramp(-.18,-.055,u)*ramp(.24,.09,u)*ramp(-.36,-.16,v)*ramp(.19,.084,v)
        # Keep some crease contrast. A thin bright ridge next to a
        # dark fold must not be lifted along with the fold.
        upper=cv2.GaussianBlur(exposure,(0,0),.014*span)
        shadow=np.clip(np.minimum(-coarse-.28,-upper-.22),0,1.12)
        shift=.72*shadow*inside*strength*ramp(.04,.31,mass)*ramp(-3.6,-2.1,exposure)
        colour,_=two_sided(c,support,.045*span)
        tint=np.log2((tone/reference+.001)/(colour/np.maximum((colour@LUMA)[:,:,None],.001)+.001))
        value=c*np.exp2(shift[:,:,None]*(1.+np.clip(tint,-.32,.32)))
        out[frame]=encode(value)
    return out


def encode(a):
    result=np.where(a<.0031308,12.92*a,1.055*np.maximum(a,0.)**(1/2.4)-.055)
    return np.uint8(np.clip(np.rint(result*255),0,255))


def balance(rgb,points,labels):
    """Return a separate conditioning image and auditable before/after meters."""
    initial=paired(rgb,points)
    lights={'uneven side lighting','nasal side shadow','nasal wing shadow'}
    if not lights.intersection(initial['flags']):
        return rgb.copy(),dict(applied=False,initial=initial,final=initial)
    gain=gain_field(rgb,points,labels)
    # Multiplication in linear light preserves hue, avoiding a copied mask
    # of corrected RGB and preserving real asymmetries such as freckles.
    a=linear(rgb)*np.exp2(gain)
    out=encode(a)
    out=sidewall(out,points,labels,paired(out,points))
    final=paired(out,points)
    if (abs(final['sideEV'])>abs(initial['sideEV'])+.05
            or max(final['nasalEV'])>max(initial['nasalEV'])+.05):
        raise ValueError('Directional correction would make lighting less even')
    return out,dict(applied=True,initial=initial,final=final,
                    rangeEV=[round(float(gain.min()),4),round(float(gain.max()),4)],
                    changedFraction=float(np.mean(abs(gain)>.02)))


def build(source):
    """Derive a single conditioning image from a checked camera and its labels."""
    from banana import sha
    from clay.observations import checked,rgb
    front,mask,points=[source/key for key in ('front.png','mask.png','front.points.json')]
    record=json.loads(points.read_text())
    inputs={front.name:checked(front,source/'concept.png'),
            mask.name:checked(mask,front),points.name:sha(points)}
    if record['sha256']!=inputs[front.name]:
        raise ValueError('Different source of exposure landmarks')
    image,measurement=balance(rgb(front),record['points'],rgb(mask))
    return image,dict(inputs=inputs,exposure=measurement)


def checked_conditioning(file,source):
    """Prevent any manual retouch or failed light study entering a new sheet."""
    from banana import sha
    from clay.observations import rgb
    record=json.loads(file.with_suffix('.json').read_text())
    image,expected=build(source)
    if (expected['exposure']['final']['flags'] or record.get('inputs')!=expected['inputs']
            or record.get('sha256')!=sha(file) or not np.array_equal(image,rgb(file))):
        raise ValueError('Unverified conditioning or residual shadow')
    return file
