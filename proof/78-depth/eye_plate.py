"""Exterior clearance and visible sclera. Render both real exports."""
import sys
import cv2
from render import (HERE,read,sha,np,Image,ImageDraw,TEXT,BG,MINT,DIM,GOLD,FIRE,
                    page,label,export,Source,frame,extract,check_export,raster)
from clay.verify import Rig
from orbital import RINGS


def optical(rig,cam,box,size,marks):
    w,h = size
    x,y,width,height = box
    factor = 2*w/width
    m = cam.resample(factor,(x*factor,y*factor))
    def depth(key):
        v,t = rig.parts[key]
        return raster(m.project(v),t,2*w,2*h)[2]
    visible = depth('Eyes')>depth('Skin')
    want = np.zeros_like(visible,np.uint8)
    for top,bottom,iris in RINGS:
        poly = marks[top+bottom[-2:0:-1]]
        points = m.project(np.c_[poly,np.zeros(len(poly))])[:,:2]
        cv2.fillPoly(want,[np.rint(points).astype('int32')],1)
    rgb = np.full((*visible.shape,3),(37,48,54),np.uint8)
    rgb[visible] = FIRE
    rgb[want>0] = GOLD
    rgb[(want>0)&visible] = MINT
    return Image.fromarray(cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA))


def render(name):
    w,h,gap = 548,205,12
    size = w,h
    panel = page(72+3*w+2*gap,1720,name+'    /    Rigid eye inserts',
        'The lid and the visible opening',
        'One portrait frame for every export. The analytic contact test also checks triangles hidden from this camera.')
    s = Source(name)
    cam = s.camera('front')
    with np.load(s.cal/'scaffold.npz',allow_pickle=False) as rec:
        p = rec['p']
    center = cam.project(np.zeros(3))[:2]
    box = frame(center,cam.scale*120,size)
    for j,key in enumerate(('four','ten','direct')):
        y = 202+j*490
        cap = dict(four='Four main views',ten='All ten views',direct='Replacement sheet only')[key]
        info = read(HERE/name/'fits'/(key+'-checked.json'))['fit']
        for k,stage in enumerate(('before','after')):
            r = info[stage]
            model = key if not k else key+'-checked'
            x = 36+k*(w+gap)
            tile = s.clay('front',model,box,size,aa=3)
            panel.paste(tile,(x,y))
            rig = Rig(check_export(name,model))
            retina = optical(rig,cam,box,size,p)
            panel.paste(retina,(x,y+h+5))
            contact = sum(o['intersections'] for o in r['poses']['Rest'])
            area = sum(o['satelliteMm2'] for o in r['optical'])
            label(panel,(x,y-34),('Before' if not k else 'After')+f'    /    {contact} contacts    /    {area:.2f} mm² detached',18,DIM,'bold')
        x = 36+2*(w+gap)
        label(panel,(x,y-34),cap+'    /    Chosen portrait',18,MINT,'bold')
        panel.paste(extract(s.source('front'),box,size),(x,y))
        jx = y+h+24
        label(panel,(x,jx),'Aperture IoU, before and after',20,TEXT,'bold')
        for idx,(left,right) in enumerate(zip(info['before']['optical'],info['after']['optical'])):
            label(panel,(x,jx+42+idx*36),f"Eye {idx+1}     {left['iou']:.3f}   →   {right['iou']:.3f}",21,MINT,'mono')
    for j,(color,title) in enumerate([(MINT,'In both openings'),(FIRE,'Extra visible insert'),(GOLD,'Missing from opening')]):
        x = 36+j*(w+gap)
        ImageDraw.Draw(panel).rectangle((x,1650,x+20,1670),fill=color)
        label(panel,(x+34,1650),title,21,TEXT,'bold')
    export(panel,HERE/name/'eyes.jpg')


if __name__=='__main__':
    for name in sys.argv[1:]:
        render(name)
