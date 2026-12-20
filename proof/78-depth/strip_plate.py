"""Paired section plots and matched GLB close-ups in the original portrait camera."""
from common import HERE,read,sha,np
from render import Source,Clay,page,label,frame,extract,export,ImageDraw,TEXT,DIM,MINT,SKY,FIRE,GOLD,BG
from strip_response import METHODS,FRONTS,file,PROTOCOL
from compare import check_export
from scipy.ndimage import gaussian_filter1d

TEAL = (111,227,201)
VIOLET = (186,153,242)
PEOPLE = ('orla','arun')


def data(n,*,partial=False):
    base = HERE/n/'section-response'
    doc = read(base/'inputs.json')
    assert doc['protocol']==sha(PROTOCOL)
    assert doc['program']==sha(HERE/'strip_response.py')
    curves = {k:v['native'] for k,v in doc['inputs'].items()}
    for m in METHODS:
        path = base/(m+'.json')
        if not path.exists() and partial:
            continue
        r = read(path)
        assert r['inputs']==sha(base/'inputs.json') and r['base']==sha(check_export(n,m))
        curves[m] = r['effect']
    return doc,curves


def relief(row):
    x = gaussian_filter1d(np.asarray(row['depth']),3.)
    y = x-np.linspace(x[0],x[-1],len(x))
    assert abs(max(y)-row['section']['height'])<.0001
    return y


def signal(pair):
    return .5*(np.asarray(pair['positive']['depth'])-np.asarray(pair['negative']['depth']))


def legend(im,x,y,items):
    d = ImageDraw.Draw(im)
    for i,(_,tag,c) in enumerate(items):
        start = x+i*151
        d.line((start,y,start+24,y),c,5)
        label(im,(start+34,y),tag,18,c,'bold','lm')


def chart(im,x,y,xs,items,values,vertical,step):
    low,high = vertical
    d = ImageDraw.Draw(im)
    def u(t):
        return x+(t+21)*728/42
    def v(z):
        return y+292*(high-z)/(high-low)
    for level in np.arange(0,high+.0001,step):
        d.line((x,v(level),x+728,v(level)),(58,72,81) if level else DIM,1 if level else 2)
        label(im,(x-10,v(level)),f'{level:g}',17,DIM,'mono','rm')
    for col in [-20,-10,0,10,20]:
        d.line((u(col),v(low),u(col),v(low)+6),DIM)
        label(im,(u(col),v(low)+9),str(col),16,DIM,'mono','ma')
    if high<5:
        for i in (-10.5,10.5):
            d.line((u(i),y,u(i),v(low)),(84,101,110),1)
    for j,(k,_,color) in enumerate(items):
        sample = np.asarray(values[k])
        if sample.min()<low or sample.max()>high:
            raise ValueError((k,sample.min(),sample.max(),vertical))
        line = [(u(t),v(z)) for t,z in zip(xs,sample,strict=True)]
        if k=='off':
            for i in range(0,len(line)-1,6):
                d.line(line[i:i+4],color,3)
        else:
            d.line(line,color,5 if k in ('ten','requested') else 3,joint='curve')


def graphs():
    before = [('front','Portrait',TEXT),('atlasFront','Sheet',GOLD),('legacy','Study 75',FIRE),
              ('off','Off',VIOLET),('ten','Ten',TEAL)]
    perturbed = [('requested','Requested',TEXT),('legacy','Study 75',FIRE),('off','Off',VIOLET),
                 ('four','Four',GOLD),('ten','Ten',TEAL)]
    im = page(1810,1170,'Signed depth test    /    saved inputs',
        'The width and the response to depth tell different stories',
        'The left plots use the original inputs. On the right each curve gives half the difference between raised and recessed versions of the same two frontal maps.')
    for x,items,title in [(176,before,'Original relief above the chord, mm'),(1020,perturbed,'Change in depth, mm')]:
        label(im,(x,174),title,25,TEXT,'bold')
        legend(im,x,236,items)
    for j,n in enumerate(PEOPLE):
        doc,curves = data(n)
        x = doc['x']
        y = 287+409*j
        label(im,(33,y+12),n.title(),31,TEAL,'serif')
        z = {m:relief(curves[m]['baseline']) for m,_,_ in before}
        chart(im,176,y,x,before,z,(-2,31),5)
        z = {m:signal(curves[m]) for m,_,_ in perturbed if m!='requested'}
        z['requested'] = doc['intendedMm']
        chart(im,1020,y,x,perturbed,z,(-.75,3.2),.5)
    label(im,(907,1052),'Horizontal position relative to the frontal origin, model mm',19,DIM,'bold','ma')
    label(im,(36,1100),'Each curve averages the same ten 0.2 mm rows. Only the two frontal fields change. All other depths and normals used for each fit stay fixed.',20,DIM)
    export(im,HERE/'section-change.jpg')


def clay(checked=True):
    from strip_finish import cleared
    w,h = 416,364
    im = page(4*(w+15)+57,1148,'Matched clay    /    ten directions    /    '+
              ('eye clearance checked' if checked else 'before eye clearance'),
        'Changing depth at the measured flanks',
        'The gold ticks mark the same row 19 mm below the pupil line. The three clay columns use identical cameras, light and scale. The photographs are unchanged.')
    for i,title in enumerate(('Chosen portrait','Recessed input','Original input','Raised input')):
        label(im,(36+i*(w+15)+w/2,170),title,23,MINT,'bold','ma')
    for j,n in enumerate(PEOPLE):
        s = Source(n,'saved')
        cam = s.camera('front')
        size = w,h
        y = 214+458*j
        box = frame(cam.project(np.array([0.,-19.,0.]))[:2],67*cam.scale,size)
        m = 'ten-checked' if checked else 'ten'
        original = check_export(n,m)
        record = read(HERE/n/'section-response'/(m+'.json'))
        for i,k in enumerate(('portrait','minus','original','plus')):
            x = 36+(w+15)*i
            if k=='portrait':
                item = extract(s.source('front'),box,size)
                caption = n.title()+'    /    saved portrait'
            else:
                p = original if k=='original' else (cleared if checked else file)(s,'ten',k)
                expected = record['base'] if k=='original' else (
                    record[k]['fit']['sha256'] if checked else record[k]['sha256'])
                assert sha(p)==expected
                item = Clay(s.fixture.geometry(p)[0]).draw(cam,box,size,aa=3)
                result = record['effect'][('negative','baseline','positive')[i-1]]['section']
                caption = f"Width {result['width']:.1f} mm    ·    height {result['height']:.2f} mm"
            d = ImageDraw.Draw(item)
            for x0 in (0,w-32):
                d.line((x0,h/2,x0+31,h/2),GOLD,4)
            im.paste(item,(x,y))
            label(im,(x+w/2,y+h+16),caption,20,TEXT,'bold','ma')
    export(im,HERE/('section-clay.jpg' if checked else 'section-raw.jpg'))


if __name__=='__main__':
    import sys
    if '--clay' not in sys.argv:
        graphs()
    clay(False)
    clay()
