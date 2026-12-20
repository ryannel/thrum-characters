"""One legible display of the same three quadrature points per triangle."""
import sys
import cv2
from render import (HERE,Image,ImageDraw,BG,MINT,TEXT,DIM,GOLD,SKY,FIRE,LOSS,read,np,
                    face,label,export,page,obstruction,raster,unit,interp,normals)
from reach import reach
from clay.project import rotation
from turnaround.sampling import areas

PURPLE = (180,145,255)
GAIN = [((127,166,200),'Main'),(GOLD,'Oblique'),(MINT,'High or low'),(LOSS,'Blind')]
TRUST = [(MINT,'Agrees'),(PURPLE,'Mixed'),(GOLD,'Unconfirmed'),(FIRE,'Conflict'),(LOSS,'Blind')]


def draw(geometry,classes,region,span,size,legend):
    v,t,n = geometry
    roi = areas(v,t,span)[1][region]
    R = rotation(0,82 if region=='crown' else -66)
    p = v@R.T
    p[:,1] *= -1
    selected = p[np.unique(t[roi]),:2]
    w,h = size
    scale = 2*min(np.array(size)/(np.ptp(selected,axis=0)*1.12))
    center = (selected.max(0)+selected.min(0))/2
    p[:,:2] = (p[:,:2]-center)*scale+[w,h]
    hit,bar,z = raster(p,t,2*w,2*h)
    occ = obstruction(z,hit,scale)
    visible = hit>=0
    inside = visible&roi[hit]
    image = np.full((*hit.shape,3),BG,np.uint8)
    image[visible] = [89,98,107]
    # The nearest quadrature point in barycentric coordinates.
    weights = bar[inside]
    j = np.argmax(np.c_[1-weights.sum(1),weights],axis=1)
    group = classes[3*hit[inside]+j]
    palette = np.array([colour for colour,_ in legend])
    image[inside] = palette[group]
    directions = unit(interp(normals(v,t),t,hit[visible],bar[visible]))@R.T
    value = .49+.51*np.maximum(0,directions@[-.41,.4,.82])
    image[visible] = image[visible]*value[:,None]*(.35+.65*occ[visible][:,None])
    return Image.fromarray(cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA))


def render(name):
    w,h,gap = 402,402,12
    W = 72+4*w+3*gap
    H = 1380
    im = page(W,H,name+'    /    Observed surface','What the extra cameras reveal',
              'The same baseline head at both poses. Colour marks the fixed scalp or jaw region. Grey lies outside that region.')
    for j,(group,legend) in enumerate([('First useful angle',GAIN),('Depth support from other cameras',TRUST)]):
        x0 = 36+j*(w+gap)*2
        label(im,(x0,168),group,26,TEXT,'bold')
        x = x0
        for color,title in legend:
            pen = ImageDraw.Draw(im)
            pen.rounded_rectangle((x,215,x+16,231),radius=3,fill=color)
            label(im,(x+25,214),title,18,DIM,'bold')
            x += int(pen.textlength(title,font=face(18,'bold')))+55
    span = read(HERE/name/'cameras.json')['span']
    for j,(target,cap) in enumerate([('saved','Saved sheet'),('direct','Replacement sheet')]):
        geometry,gain,trust = reach(name,target)
        report = read(HERE/name/(target+'-reach.json'))
        y = 316+515*j
        label(im,(36,y-58),cap,23,MINT,'bold')
        for i,k in enumerate(['crown','underside']*2):
            x = 36+(w+gap)*i
            cls,legend = (gain,GAIN) if i<2 else (trust,TRUST)
            im.paste(draw(geometry,cls,k,span,(w,h),legend),(x,y))
            region = report['regions'][k]
            pole = region['firstSupported']['pole']
            angle = 'Crown' if k=='crown' else 'Under jaw'
            message = (f"{pole['totalMm2']:,.0f} mm² gained" if i<2 else
                       f"{pole['anyAgreement']:,.0f} mm² of gain supported")
            label(im,(x+w/2,y+h+11),angle+'   ·   '+message,18,TEXT,'bold','ma')
    label(im,(36,H-76),'Gain counts surface that first receives usable sampling from above or below. Support requires agreement with a second direction.',19,DIM)
    label(im,(36,H-44),'Mixed includes both agreeing and conflicting observations. Visible facial hair can obscure the skin underneath.',19,DIM)
    export(im,HERE/name/'reach.jpg')


if __name__=='__main__':
    for name in sys.argv[1:]:
        render(name)
