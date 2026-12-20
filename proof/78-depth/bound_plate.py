"""Visualise one source interval and the other image's largest possible first hit."""
import sys
from render import (HERE,Source,np,Image,ImageDraw,BG,DIM,TEXT,MINT,GOLD,SKY,FIRE,
                    page,label,read,sha,export,frame,extract,score)
from turnaround.fields import measurement
from depth.rays import digest
from ray_bounds import bound

PANEL = (29,42,49)


def chart(im,left,top,w,h,src,sample,limit):
    x0,y0,x1,y1 = sample['peerRectInclusive']
    _,ok,z = src.domain(src.front)
    # Closest value among ALL rows of the inflated search strip.
    all_valid = ok[y0:y1+1].all(0)
    curve = z[y0:y1+1].max(0).astype(float)+limit
    assert np.isclose(curve[x0:x1+1].max(),sample['highestOccluderMm'])
    cam = src.camera(src.front)
    centre = cam.offset[0]
    unit = cam.scale
    radius = np.ceil(max(abs(x0-centre),abs(x1-centre))/unit/10+1)*10
    a,b = int(centre-radius*unit),int(centre+radius*unit)
    columns = np.arange(max(a,0),min(b,len(curve)))
    good = columns[all_valid[columns]]
    endpoints = np.asarray(sample['endpoints'])
    def extremes(values):
        return np.floor(values.min()/10)*10,np.ceil(values.max()/10)*10
    low,high = extremes(np.r_[curve[good],endpoints[:,2]])
    draw = ImageDraw.Draw(im)
    draw.rectangle((left,top,left+w,top+h),PANEL)
    x,y = left+64,top+54
    wi,he = w-101,h-112
    def X(u):
        return x+wi*(u-a)/(b-a)
    def Y(q):
        return y+he*(high-q)/(high-low)
    draw.rectangle((X(x0),y,X(x1),y+he),(62,61,51))
    label(im,(left+20,top+15),'Front camera depth in mm     /     nearer at top',18,TEXT,'bold')
    for tick in np.arange(low,high+1,10):
        draw.line((x,Y(tick),x+wi,Y(tick)),(61,76,82))
        label(im,(x-10,Y(tick)),str(round(tick)),15,DIM,'mono','rm')
    for offset in range(-int(radius),int(radius)+1,20):
        u = X(centre+offset*unit)
        draw.line((u,y+he,u,y+he+5),DIM)
        label(im,(u,y+he+15),str(offset),15,DIM,'mono','ma')
    label(im,(x+wi/2,top+h-21),'Horizontal position in the front camera, mm',15,DIM,anchor='ma')
    for run in np.split(good,np.where(np.diff(good)>1)[0]+1):
        if len(run)>1:
            draw.line([(X(i),Y(curve[i])) for i in run],MINT,3)
    draw.line([(X(a),Y(c)) for a,b,c in endpoints],GOLD,5)
    near = Y(sample['lowestProjectionMm'])
    far = Y(sample['highestOccluderMm'])
    right = (x0+x1)/2<centre
    tick = X(x1)+9 if right else X(x0)-9
    for v in (near,far):
        draw.line((tick-6,v,tick+6,v),GOLD,2)
    draw.line((tick,near,tick,far),GOLD,2)
    # Place the numeric result outside the drawing, leaving the curve unobstructed.


def draw(job):
    name,kind = job.split('/')
    src = Source(name,kind)
    saved = kind=='saved'
    result = read(HERE/name/(kind+'-bounds.json'))
    assert sha(src.native/'registration.json')==result['evidence']
    lim = result['toleranceMm']
    peer = measurement(src.native,src.front,src.raw)
    w,h = 416,386
    W = 1692
    im = page(W,1160,name+'     /     '+('Saved maps' if saved else 'Replacement maps'),
              'Can the front image hide the point seen from the side?',
              'The tip window is fixed on the starting head. Each gold circle marks the smallest positive gap there. Both maps have their full depth allowance.')
    for x,title in ((36,'Profile depth  /  tip window'),(468,'Front depth  /  possible location'),(900,'Gold is the profile point. Teal is the closest allowed front surface.')):
        label(im,(x,165),title,19,MINT,'bold')
    for i,side in enumerate(('left','right')):
        row = result['pairs'][side][src.front]
        sample = row['witness']['tip']
        count = row['regions']['tip']
        source = measurement(src.native,side,src.raw)
        bounds = bound(source,peer,lim)
        assert row['challenged']==digest(bounds>0)
        origin,crop,mask = score.windows(source,src.fixture,src.domain(side)[0])['tip']
        assert digest(mask)==count['mask']
        base = np.array(src.depth(side))
        sel = mask & source.valid[crop]
        base[crop][sel] = np.where((bounds[crop][sel]>0)[:,None],FIRE,SKY)
        u,v = sample['pixel']
        offset = .27*src.fixture.span*source.camera.scale
        box = frame((u+offset*(1 if i==0 else -1),v-.2*offset),1.25*src.fixture.span*source.camera.scale,(w,h))
        back = extract(Image.fromarray(base),box,(w,h))
        px = (u+.5-box[0])*w/box[2]
        py = (v+.5-box[1])*h/box[3]
        p = ImageDraw.Draw(back)
        p.ellipse((px-11,py-11,px+11,py+11),outline=BG,width=6)
        p.ellipse((px-10,py-10,px+10,py+10),outline=GOLD,width=3)
        y = 201+464*i
        im.paste(back,(36,y))
        j,r,k,t = sample['peerRectInclusive']
        cx = peer.camera.offset[0]
        span = src.fixture.span*peer.camera.scale
        box = frame((cx,(r+t)/2-.2*span),2.56*span,(w,h))
        front = extract(src.depth(src.front),box,(w,h))
        a,b = (j-box[0])*w/box[2],(k+1-box[0])*w/box[2]
        c = ((r+t+1)/2-box[1])*h/box[3]
        p = ImageDraw.Draw(front)
        p.line((0,c,w,c),BG,2)
        p.line((a,c,b,c),GOLD,4)
        for e in (a,b):
            p.line((e,c-9,e,c+9),BG,5)
            p.line((e,c-8,e,c+8),GOLD,3)
        im.paste(front,(468,y))
        chart(im,900,y,W-936,h,src,sample,lim)
        info = f"{side.title()}   ·   {count['challenged']:,} of {count['valid']:,} in conflict"
        label(im,(36,y+h+16),info,20,TEXT,'bold')
        label(im,(468,y+h+16),f"Profile pixel ({u}, {v})   ·   {k+1-j} × {t+1-r} front pixels",18,TEXT)
        label(im,(900,y+h+16),f"Smallest gap    {sample['lowestProjectionMm']:.3f}  −  {sample['highestOccluderMm']:.3f}  ≈  {sample['gapMm']:.3f} mm",21,GOLD,'bold')
    label(im,(36,1120),'Red marks conflicts. Blue marks unproven cases. The calculation uses every native pixel in the gold strip and assumes no unresolved peak between rays.',18,DIM)
    export(im,HERE/name/(kind+'-bounds.jpg'))


if __name__=='__main__':
    for job in sys.argv[1:]:
        draw(job)
