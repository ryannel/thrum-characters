"""One unmodified row through a new crease above the ear.

This location was chosen after seeing the discrepancy. It is not available
to the solver or to the per-view gates. Report every version on the same row.
"""
from common import HERE,ROOT,read,sha,save,np
from chord_fit import path
from compare import check_export
from depth.chords import integral,height
from render import Source,Clay,page,label,frame,extract,export,ImageDraw,TEXT,DIM,MINT,SKY,FIRE,GOLD
from turnaround.fields import measurement
from base import unit,normals
from raster import interp

X,Y = 1110,906
PAPER = HERE/'orla'
LABELS = {'legacy':'Study 75','off-checked':'Depth disabled','ten-checked':'Ten views',
          'cage':'Early correction','coupled':'Late correction','guarded':'Guarded correction'}


def sources():
    for k in LABELS:
        if k in ('legacy','off-checked','ten-checked'):
            yield k,check_export('orla',k)
        else:
            file = path('orla','saved',k)
            info = read(PAPER/'chords'/(('saved' if k=='guarded' else k)+'.json'))
            assert info['glb']==sha(file)
            yield k,file


def check(s):
    k = 'right'
    m = measurement(s.native,k,s.raw,normals=True)
    loc = s.camera(k)
    radius = read(HERE/'tolerances.json')['limits']['local']['sigmaSpan']*s.fixture.span
    step = round(.5*radius*loc.scale)
    sample = X+np.arange(-2,3)*step
    x = np.arange(X-6*step,X+6*step+1)
    assert np.all(m.valid[Y,x])
    observed = m.normal[Y,sample].astype(float)
    ref = m.z[Y,sample].astype(float)
    result = dict(x=X,y=Y,columns=sample,profileColumns=x,requestedRadiusMm=radius,
        actualRadiusMm=2*step/loc.scale,evidence=sha(s.native/'registration.json'),
        right=loc.record(),range=m.z[Y,x],normals=m.normal[Y,x],fiveMm=ref,
        byDepth=height(ref),bySlopes=integral(observed,2*step/loc.scale,0),models={})
    for key,file in sources():
        v,t = s.fixture.geometry(file)[0]
        h,b,z = m.render(v,t)
        assert np.all(h[Y,x]>=0)
        n = unit(interp(normals(v,t),t,h[Y,x],b[Y,x]))@loc.R.T
        angle = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n,m.normal[Y,x]),-1.,1.)))
        row = dict(glb=sha(file),range=z[Y,x],normals=n,fiveMm=z[Y,sample],heightMm=height(z[Y,sample].astype(float)),
                 angularMedian=np.median(angle),angularPeak=angle.max(),rangeMedian=np.median(abs(z[Y,x]-m.z[Y,x])),
                 angularError=angle)
        result['models'][key] = row
        print(key,'height',row['heightMm'],'peak angle',row['angularPeak'],'range median',row['rangeMedian'])
    print('Independent heights',result['byDepth'],result['bySlopes'])
    xyz = loc.unproject(np.array([X,Y,result['models']['ten-checked']['fiveMm'][2]]))
    result['pointMm'] = xyz
    result['cameras'] = {}
    file = check_export('orla','ten-checked')
    model = s.fixture.geometry(file)[0]
    for key in s.views:
        o = measurement(s.native,key,s.raw)
        u,v,d = o.camera.project(xyz)
        i,j = np.rint([u,v]).astype(int)
        assert 0<=i<o.z.shape[1] and 0<=j<o.z.shape[0]
        h,b,z = o.render(*model)
        domain = s.domain(key)[0]
        edge = np.where(domain[j])[0]
        row = dict(projected=[u,v,d],pixel=[i,j],valid=bool(o.valid[j,i]),camera=o.camera.record(),
                   observed=o.z[j,i] if o.valid[j,i] else None,
                   depthGapMm=o.z[j,i]-d if o.valid[j,i] else None,
                   rayToHorizontalRimMm=min(i-edge[0],edge[-1]-i)/o.camera.scale,
                   firstHitGapMm=z[j,i]-d if h[j,i]>=0 else None)
        result['cameras'][key] = row
        print(key,'range demand',row['depthGapMm'],'occlusion',row['firstHitGapMm'],
              'horizontal margin',row['rayToHorizontalRimMm'])
    save(PAPER/'ridge.json',result)
    return result

def plate(s,report):
    im = page(1680,1144,'Orla    /    saved right camera    /    row '+str(Y),
              'A ridge unsupported by either map',
              'Five fixed pixels span a chord above the ear. The plots show the wider 36 mm strip. The same range and camera are used throughout.')
    draw = ImageDraw.Draw(im)
    cam = s.camera('right')
    cols = np.asarray(report['columns'])
    size = 396,336
    box = frame([X,Y+cam.scale*9],cam.scale*72,size)
    palette = {'source':MINT,'ten-checked':FIRE,'cage':SKY,'guarded':GOLD}
    models = dict(sources())
    for i,(tag,color) in enumerate(palette.items()):
        x0,y0 = 30+408*i,199
        if tag=='source':
            tile = extract(s.source('right'),box,size)
            txt = 'Colour reference'
            note = f"Depth {-report['byDepth']:+.2f}   Normals {-report['bySlopes']:+.2f} mm"
        else:
            tile = Clay(s.fixture.geometry(models[tag])[0]).draw(cam,box,size,aa=2)
            txt = LABELS[tag]
            note = 'Projection   '+format(-report['models'][tag]['heightMm'],'+.2f')+' mm'
        im.paste(tile,(x0,y0))
        label(im,(x0,y0-37),txt,size=23,style='bold',ink=color)
        label(im,(x0,y0+size[1]+13),note,size=20,style='mono')
        xx = x0+size[0]*(cols+.5-box[0])/box[2]
        yy = y0+size[1]*(Y+.5-box[1])/box[3]
        for x in xx:
            draw.ellipse([x-3,yy-3,x+3,yy+3],fill=(20,30,36),outline=color,width=2)
    for i,(field,title,lo,hi) in enumerate([('range','Depth towards the camera, mm',54.,74.),
                                             ('normals','Horizontal component of tilt, degrees',-40.,40.)]):
        ox = 31+i*817
        x0,y0 = ox+64,684
        x1,y1 = x0+710,y0+324
        label(im,(ox,618),title,size=23,style='bold')
        xs = np.asarray(report['profileColumns'])
        def cx(x):
            return x0+(x-xs[0])/(xs[-1]-xs[0])*(x1-x0)
        def cy(y):
            return y0+(hi-y)/(hi-lo)*(y1-y0)
        for value in np.linspace(lo,hi,5):
            y = cy(value)
            draw.line((x0,y,x1,y),fill=(59,74,79),width=1)
            label(im,(x0-12,y),str(int(value)),anchor='rm',size=18,ink=DIM,style='mono')
        pitch = cam.scale
        for offset in (-15,-10,-5,0,5,10,15):
            x = cx(X+offset*pitch)
            draw.line((x,y0,x,y1),fill=(59,74,79),width=1)
            label(im,(x,y1+16),str(offset),anchor='ma',size=18,ink=DIM,style='mono')
        label(im,((x0+x1)/2,y1+54),'Horizontal distance from the centre sample, mm',anchor='ma',size=19,ink=DIM)
        for tag,color in palette.items():
            values = np.asarray((report if tag=='source' else report['models'][tag])[field])
            if i:
                values = np.degrees(np.arcsin(values[:,0].clip(-1,1)))
            y = cy(values)
            assert y.min()>=y0 and y.max()<=y1,(i,tag,values.min(),values.max())
            draw.line(list(zip(cx(xs),y)),fill=color,width=3,joint='curve')
            for x in cols:
                u,v = cx(x),y[x-xs[0]]
                draw.ellipse((u-4,v-4,u+4,v+4),fill=color)
    label(im,(31,1107),'Positive projection brings the middle sample closer than the line through both ends. Dots mark the same five pixels in every panel.',size=19,ink=DIM)
    export(im,PAPER/'ridge.jpg')


if __name__=='__main__':
    source = Source('orla')
    plate(source,check(source))
