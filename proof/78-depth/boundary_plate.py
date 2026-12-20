"""One misplaced first hit in both orders, with the original profile samples."""
from common import HERE,read,sha,np,save
from render import Source,ImageDraw,frame,extract,export,Clay,label,page,MINT,TEXT,DIM,GOLD,SKY,FIRE
from compare import check_export
from turnaround.fields import measurement
from additional import records

COLOURS = [MINT,(189,174,238),GOLD,(241,119,97)]


def graph(im,x0,y0,w,h,series,position,radius):
    draw = ImageDraw.Draw(im)
    zs = np.concatenate([z[np.isfinite(z)] for _,z in series])
    low = np.floor(zs.min()/20.)*20.
    high = np.ceil(zs.max()/20.)*20.
    def point(dx,z):
        return (int(round(x0+(dx/radius+1)*w/2)),int(round(y0+h*(high-z)/(high-low))))
    for z in np.arange(low,high+1,20.):
        x,y = point(-radius,z)
        draw.line((x,y,x+w,y),fill=(59,74,79),width=1)
        label(im,(x-10,y),str(int(z)),17,DIM,'normal','rm')
    mid = x0+w/2
    draw.line((mid,y0,mid,y0+h),fill=TEXT,width=1)
    for dx in [-radius,0.,radius]:
        x,y = point(dx,low)
        label(im,(x,y+11),f'{dx:g}',16,DIM,'normal','ma')
    for (x,z),colour in zip(series,COLOURS,strict=True):
        previous = None
        for a,b in zip(x,z,strict=True):
            if np.isfinite(b) and abs(a)<=radius:
                p = point(a,b)
                if previous is not None:
                    draw.line([previous,p],fill=colour,width=3)
                previous = p
            else:
                previous = None
    for z,col in zip(position,COLOURS,strict=True):
        if z is not None:
            x,y = point(0.,z)
            draw.ellipse((x-5,y-5,x+5,y+5),fill=col,outline=TEXT,width=1)


def draw():
    s = Source('orla','saved')
    k = s.front
    assert not s.range_only(k)
    evidence = read(HERE/'orla/saved-edges.json')
    old = check_export('orla','ten-checked')
    assert evidence['glb']==sha(old)
    test = records('orla','saved','visibility')[0]
    view,close = [measurement(s.native,j,s.raw) for j in (k,'front')]
    assert np.array_equal(view.camera.R,close.camera.R)
    assert view.camera.offset[2]==close.camera.offset[2]
    meshes = [s.fixture.geometry(f)[0] for f in (old,test)]
    surfaces = [Clay(geo) for geo in meshes]
    fields = [view.render(*geo)[2] for geo in meshes]
    w,h = size = (368,426)
    x0 = 36+3*(w+12)+56
    im = page(x0+732,2*(h+104)+202,'Orla    /    Saved sheet    /    Fixed front camera',
              'How an ear replaces a cheek in a depth render',
              'Gold marks the sampled row and centre pixel. The graph shows the nearest surface along that row in model mm. Larger values are closer.')
    for j,key in enumerate(('Sheet','Checked','Visibility test')):
        label(im,(36+(w+12)*j+w/2,179),key,21,TEXT,'bold','ma')
    for i,(tag,col) in enumerate(zip(('Sheet depth','Close depth','Checked','Visibility test'),COLOURS,strict=True)):
        x = x0+168*i
        ImageDraw.Draw(im).line((x,191,x+20,191),fill=col,width=4)
        label(im,(x+27,191),tag,17,col,'bold','lm')
    data = {}
    for j,region in enumerate(('earA','earB')):
        row = evidence['views'][k]['regions'][region]['witness']
        u,v = row['actual']['pixel']
        y0 = 220+j*(h+82)
        box = frame((u,v),42.*view.camera.scale,size)
        for i in range(3):
            x = 36+i*(w+12)
            patch = extract(s.source(k),box,size) if i==0 else surfaces[i-1].draw(view.camera,box,size)
            zone = ImageDraw.Draw(patch)
            length = 6./42.*w
            zone.line((w/2-length,h/2,w/2+length,h/2),fill=GOLD,width=2)
            zone.ellipse((w/2-5,h/2-5,w/2+5,h/2+5),outline=GOLD,width=2)
            im.paste(patch,(x,y0))
            value = f'Pixel ({u}, {v})' if i==0 else f"Error {fields[i-1][v,u]-view.z[v,u]:+.2f} mm"
            label(im,(x+w/2,y0+h+9),value,19,TEXT,'bold','ma')
        def line(a,x,y,z):
            idx = np.arange(int(x)-int(7*a.camera.scale),int(x)+int(7*a.camera.scale)+1)
            y = int(round(y))
            return (idx-x)/a.camera.scale,np.where(a.valid[y,idx],z[y,idx],np.nan)
        ref = view.camera.unproject(np.array([u,v,view.z[v,u]]))
        a,b,c = close.camera.project(ref)
        vals = [float(view.z[v,u]),None,*[float(z[v,u]) for z in fields]]
        series = [line(view,u,v,view.z),line(close,a,b,close.z),*[line(view,u,v,z) for z in fields]]
        graph(im,x0,y0+12,654,h-60,series,vals,6.)
        data[region] = dict(pixel=[u,v],closeRow=int(round(b)),closeColumn=float(a),
            values=vals,series=[dict(x=x,z=[float(i) if np.isfinite(i) else None for i in z]) for x,z in series])
        label(im,(x0+327,y0+h+9),'Horizontal distance from the marked pixel in mm',18,DIM,'normal','ma')
    label(im,(36,im.height-35),'The portrait row is the nearest to the same physical height. A broken line indicates missing reference data. Only the exact sheet ray earns agreement.',18,DIM)
    save(HERE/'orla/edge-rows.json',dict(checked=sha(old),visibility=sha(test),rows=data))
    export(im,HERE/'orla/edge-rows.jpg')


if __name__=='__main__':
    draw()
