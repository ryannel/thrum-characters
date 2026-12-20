"""Read the distributed bitmap back, independently of the drawing transforms."""
from functools import lru_cache
import cv2
import numpy as np
from .rig import VIEWS


def bounds(mask):
    """External contours ignore the digits inside the coloured camera markers."""
    contours=cv2.findContours(np.uint8(mask),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    for c in contours:
        x,y,w,h=cv2.boundingRect(c)
        m=cv2.moments(c)
        if m['m00']>0:
            yield np.array([m['m10'],m['m01']])/m['m00']+.5,w,h


def normalise(mask):
    y,x=np.where(mask)
    if not len(x):
        raise ValueError('Missing camera number')
    crop=mask[y.min():y.max()+1,x.min():x.max()+1]
    return cv2.resize(crop.astype('uint8'),(48,64),interpolation=cv2.INTER_NEAREST)>0


@lru_cache(maxsize=1)
def numbers():
    from PIL import ImageFont
    from matplotlib.font_manager import findfont,FontProperties
    face=ImageFont.truetype(findfont(FontProperties(family='DejaVu Sans',weight='bold')),96)
    masks=[]
    for i in range(1,11):
        glyph=face.getmask(str(i),mode='L')
        masks.append(normalise(np.asarray(glyph).reshape(glyph.size[::-1])>127))
    return np.stack(masks)


def read_number(image,center,radius):
    x,y=np.floor(center).astype(int)
    r=int(radius)
    region=image[y-r:y+r,x-r:x+r,1]
    a,b=np.mgrid[y-r:y+r,x-r:x+r]+.5
    mask=normalise((region<108)&(np.hypot(b-center[0],a-center[1])<.87*radius))
    score=(numbers()&mask).sum((1,2))/(numbers()|mask).sum((1,2))
    if score.max()<.65:
        raise ValueError('Unreadable camera number')
    return int(np.argmax(score))+1


def direction(x,y,side):
    return np.degrees(np.arctan2(-y,x) if side else np.arctan2(x,y))


def difference(a,b):
    return (a-b+180.)%360.-180.


def inspect_pixels(path):
    img=cv2.imread(str(path))
    if img is None:
        raise ValueError('Missing guide')
    im=img[:,:,::-1].astype(np.int16)
    h,w=im.shape[:2]
    def color(rgb,tolerance=22):
        return np.max(abs(im-rgb),axis=2)<tolerance
    mint=color([132,227,209])
    white=color([243,246,247])
    y,x=np.where(white)
    markers=[]
    for p,bw,bh in bounds(mint):
        if p[1]<.89*h and min(bw,bh)>.038*h:
            markers.append((read_number(im,p,(bw+bh)/4),p))
    rings=[p for p,bw,bh in bounds(white) if .012*h<min(bw,bh) and max(bw,bh)<.024*h]
    eyes=[p for p,bw,bh in bounds(color([255,203,112])) if p[1]<.89*h and min(bw,bh)>.006*h]
    output={}
    for side,key,indices in [(False,'top',list(range(1,9))),(True,'side',[1,9,10])]:
        group=[(k,p) for k,p in markers if (p[0]>.5*w)==side]
        if sorted(k for k,_ in group)!=indices:
            raise ValueError('Missing, duplicate or misplaced camera number in '+key)
        by_id=dict(group)
        approximate=(by_id[1]+by_id[5])*.5 if not side else (
            by_id[1]-[np.linalg.norm(by_id[9]-by_id[10]),0.])
        c=min(rings,key=lambda p:np.linalg.norm(p-approximate))
        measurements=[]
        for i in indices:
            delta=by_id[i]-c
            angle=direction(*delta,side)
            expected=VIEWS[i-1].elevation if side else VIEWS[i-1].azimuth
            error=difference(angle,expected)
            measurements.append(dict(camera=i,centre=by_id[i].round(3).tolist(),
                radiusPx=round(float(np.linalg.norm(delta)),3),requestedDeg=expected,
                measuredDeg=round(float(expected+error),4),errorDeg=round(float(error),4)))
        r=np.median([m['radiusPx'] for m in measurements])
        dx,dy=x+.5-c[0],y+.5-c[1]
        radius=np.hypot(dx,dy)
        annulus=(radius>r*.972)&(radius<r*.987)
        angles=direction(dx[annulus],dy[annulus],side)
        ticks=[]
        for target in (range(-60,61,15) if side else range(0,360,15)):
            if target in [m['requestedDeg'] for m in measurements]:
                continue  # Covered by a numbered camera marker.
            diff=difference(angles,target)
            arc=diff[abs(diff)<2.]
            if not len(arc):
                raise ValueError(f'Missing {target} degree tick in {key}')
            ticks.append(dict(targetDeg=target,errorDeg=round(float(np.mean(arc)),4)))
        output[key]=dict(pivot=c.round(3).tolist(),medianRadiusPx=float(r),
                eyes=[(p-c).round(3).tolist() for p in eyes if (p[0]>.5*w)==side],
                cameras=measurements,ticks=ticks)
    radii=[m['radiusPx'] for plane in output.values() for m in plane['cameras']]
    angular=[abs(m['errorDeg']) for plane in output.values() for m in plane['cameras']+plane['ticks']]
    output.update(width=w,height=h,maxAngularErrorDeg=max(angular),
                  radiusSpreadPx=round(max(radii)-min(radii),3))
    return output


def require_alignment(report):
    """Allow a pixel of rasterisation error at each end of a measurement."""
    top=report['top']
    side=report['side']
    px=2.
    if report['radiusSpreadPx']>px:
        raise ValueError('Guide orbit radii differ')
    if report['maxAngularErrorDeg']>np.degrees(np.arctan2(px,min(top['medianRadiusPx'],side['medianRadiusPx']))):
        raise ValueError('Guide angles differ')
    if len(top['eyes'])!=2 or len(side['eyes'])!=1:
        raise ValueError('Missing eye references')
    a,b=top['eyes']
    forward,height=side['eyes'][0]
    if forward<=0 or max(abs(height),abs(a[1]-forward),abs(b[1]-forward),abs(a[0]+b[0]))>px:
        raise ValueError('Eye references differ between projections')
    return report
