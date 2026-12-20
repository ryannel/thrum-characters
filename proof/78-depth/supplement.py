"""Visual tests for the repeated map, palette experiment and independent portrait."""
import sys
import cv2
from render import (HERE,CACHE,BG,DIM,TEXT,MINT,GOLD,SKY,FIRE,LOSS,Image,ImageDraw,
                    label,export,page,Source,Clay,fit,frame,extract,read,np,check_export,sha,face)
from plates import note


def marker(pic,pt,box):
    x,y = [(v+.5-base)*w/d for v,base,w,d in zip(pt,box[:2],pic.size,box[2:])]
    pen = ImageDraw.Draw(pic)
    for r,col,width in [(13,BG,6),(13,GOLD,3),(2,BG,2)]:
        pen.ellipse([x-r,y-r,x+r,y+r],outline=col,width=width)
    return pic


def contradiction():
    a,b = (Source('orla',cohort) for cohort in ('alternative','repeat'))
    r = read(HERE/'orla/repeat-intervals.json')
    tol = r['toleranceMm']
    w,h = 415,377
    gap = 12
    im = page(72+4*w+3*gap,1390,'Orla    /    Two measurements on one approved sheet',
         'One visible pixel cannot have both depths',
         'The same camera, silhouette and pixel coordinates in each column. Only the depth request was repeated.')
    for i,head in enumerate(['Colour','First depth','Second depth','Intervals do not overlap']):
        note(im,36+(w+gap)*i,167,head,w,MINT)
    for j,key in enumerate(('front','left')):
        k = 'atlasFront' if key=='front' else key
        y = 206+j*(h+62)
        region = r['views'][key]['regions']['bridge']
        size = (w,h)
        box = a.closeup(k,size,['bridge','tip','wings','nostrils'],1.32)
        d,m,z = a.domain(k)
        _,n,z2 = b.domain(k)
        both = m&n
        lo,hi = a.limits(k)
        maps = []
        for field,valid in [(z,m),(z2,n)]:
            grey = np.full((*z.shape,3),BG,np.uint8)
            grey[valid] = np.clip(34+210*(field[valid]-lo)/(hi-lo),24,255).astype('uint8')[:,None]
            grey[d&~valid] = GOLD
            maps.append(Image.fromarray(grey))
        canvas = np.full((*z.shape,3),BG,np.uint8)
        canvas[both] = (59,92,102)
        canvas[d&~both] = GOLD
        canvas[both&(abs(z-z2)>2*tol)] = FIRE
        for i,bmp in enumerate([a.source(k),*maps,Image.fromarray(canvas)]):
            part = extract(bmp,box,size)
            if 'witness' in region:
                q = region['witness']
                marker(part,(q['x'],q['y']),box)
            im.paste(part,(36+(w+gap)*i,y))
        message = (a.view_title(k)+f" bridge     /     {region['disjoint']:,} of {region['count']:,} incompatible rays"
                   +f"      ·      Median absolute difference {region['medianMm']:.2f} mm")
        label(im,(36,y+h+11),message,21,TEXT,'bold')
    q = r['views']['left']['regions']['bridge']['witness']
    A,B = q['firstZ'],q['secondZ']
    lower,upper = min(A,B)-2*tol,max(A,B)+2*tol
    Y = 1142
    pen = ImageDraw.Draw(im)
    transform = lambda v:350+(v-lower)/(upper-lower)*(im.width-430)
    label(im,(36,1093),f"Left profile at pixel ({q['x']}, {q['y']})     /     Each interval allows ±{tol:.3f} mm",23,MINT,'bold')
    for j,(center,colour) in enumerate([(A,SKY),(B,GOLD)]):
        y = Y+65*j
        x1,x2 = transform(center-tol),transform(center+tol)
        label(im,(36,y+7),('First' if j==0 else 'Repeat')+f'    {center:.2f} mm',23,TEXT,'bold')
        pen.line((350,y+21,im.width-80,y+21),fill=(59,92,102),width=3)
        pen.rounded_rectangle((x1,y+13,x2,y+29),radius=8,fill=colour)
        pen.ellipse((transform(center)-7,y+14,transform(center)+7,y+28),fill=BG)
        for u,v,anchor in ((x1-9,center-tol,'ra'),(x2+9,center+tol,'la')):
            label(im,(u,y+9),f'{v:.2f}',21,TEXT,'bold',anchor)
    label(im,(36,1284),f'The gap between the two intervals is {abs(B-A)-2*tol:.2f} mm. No surface on this ray can satisfy both under the frozen calibration.',22,TEXT)
    label(im,(36,1323),'Orange marks incompatible intervals throughout the crop. Teal permits overlap. The bridge counts use the fixed region inside each crop.',20,DIM)
    export(im,HERE/'orla/intervals.jpg')


def compare(name):
    s = Source(name,'saved')
    cols = [('Original portrait',None),('Saved sheet',check_export(name,'ten-checked')),
            ('Replacement',check_export(name,'direct-checked')),
            ('Expanded palette',CACHE/name/'wide/range/checked/clay.glb')]
    assert sha(cols[-1][1])==read(HERE/name/'wide/fit.json')['checked']['sha256']
    strong = HERE/name/'strength/wide.json'
    if strong.exists():
        path = CACHE/name/'strength/wide/checked/clay.glb'
        assert sha(path)==read(strong)['checked']['sha256']
        cols.append(('Stronger normals',path))
    w,h,gap = 385,456,12
    W = 72+len(cols)*(w+gap)-gap
    im = page(W,1750,name+'    /    Palette and slope follow-up',
        'Does finer depth coding improve the face?',
        'All clay views use the original cameras and verified eye clearance. Only the saved fit uses the close portrait maps.')
    for i,(tag,path) in enumerate(cols):
        x = 36+(w+gap)*i
        note(im,x,166,tag,w,MINT)
        if path:
            clay = Clay(s.fixture.geometry(path)[0])
        for j,k in enumerate(['front','left45','front']):
            cam = s.camera(k)
            if j<2:
                box = frame(cam.project(np.array([0.,-13.,-68.]))[:2],cam.scale*208,(w,h))
            else:
                box = s.closeup(k,(w,h),['tip','bridge','lips'],1.26)
            if path:
                part = clay.draw(cam,box,(w,h))
            else:
                part = extract(s.source(k),box,(w,h))
            im.paste(part,(x,202+j*(h+18)))
    label(im,(36,1643),'The first column shows the original photograph above and the saved oblique '+('depth only.' if s.old else 'reference below.'),20,DIM)
    message = ('The last column keeps the expanded map and sets normal strength from measured slope disagreement.' if strong.exists()
               else 'The last two fits use identical colour and normal observations. The change is confined to the depth map.')
    label(im,(36,1680),message,20,DIM)
    export(im,HERE/name/'palette.jpg')


if __name__=='__main__':
    contradiction()
    for name in sys.argv[1:]:
        compare(name)
