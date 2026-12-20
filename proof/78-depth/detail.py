"""Paired detail on registered, overlapping areas of approved pigment only."""
import sys
import cv2
from PIL import Image
from common import HERE,BASE,ROOT,read,sha,np,save,saved
from coverage import sources
from clay.camera_fit import original
from clay.anchors import coordinates
from clay.observations import Panel,component,shrink,DENSE
from clay.project import Camera
from clay.registration import rigid
from clay.verify import Rig
from depth.rays import face_geometry,digest
from turnaround.albedo import audit_pixels
from turnaround.capture import plate
from turnaround.sampling import visible,areas
from raster import sample


def correlation(x,y,w):
    """Same surface sites, same areas, no search or adjustment for local offsets."""
    if len(x)<2 or np.sum(w)<=0:
        return None
    a = x.astype(float)-np.average(x,weights=w)
    b = y.astype(float)-np.average(y,weights=w)
    va,vb = np.sum(w*a*a),np.sum(w*b*b)
    if min(va,vb)<=0:
        return None
    return float(np.sum(w*a*b)/np.sqrt(va*vb))


def signal(rgb,uv,pitch):
    # Source pixels, in the sheet's own image axes. A common exposure shift
    # cancels from each difference of low-pass log signals.
    code = rgb.astype('f')/255.
    light = np.where(code<.04045,code/12.92,((code+.055)/1.055)**2.4)
    grey = light@np.float32([.2126,.7152,.0722])
    del code,light
    data = {}
    for mm in (.15,.4,1.5):
        blur = cv2.GaussianBlur(grey,(0,0),mm*pitch)
        data[mm] = [np.log2(np.maximum(1.e-6,sample(blur,uv+pitch*np.float32(shift))))
                    for shift in [(0,0),(.4,0),(0,.4)]]
    return dict(broad=data[1.5],mid=[a-b for a,b in zip(data[.4],data[1.5],strict=True)],
                fine=[a-b for a,b in zip(data[.15],data[.4],strict=True)])


def fields(points,support,o,rgb):
    uv = o.cam.project(points)[:,:2]
    perceived = support[1]&(sample(o.sdf,uv)>(3.*1.5+.4)*o.cam.scale)
    native = rigid(o.cam).resample(4.)
    xy = native.project(points)[:,:2]
    assert np.allclose((uv+.5)*4.-.5,xy)
    return perceived,signal(rgb,xy,native.scale)


def records(v,t,span,panels,colour):
    n,area = face_geometry(v,t)
    w = area.repeat(3)/3.
    points = ((v[t]+v[t].mean(1)[:,None,:])*.5).reshape(-1,3)
    crown = areas(v,t,span)[1]['crown'].repeat(3)
    support = visible(v,t,n,panels)
    evidence = {k:fields(points,support[k],p,colour(k)) for k,p in panels.items()}
    ring = DENSE[:8]
    pairs = [('portrait','front'),*zip(ring,ring[1:]+ring[:1],strict=True),
             *((a,b) for a in ('above','below') for b in ring)]
    out = []
    for a,b in pairs:
        common = evidence[a][0]&evidence[b][0]
        overlap = support[a][0]&support[b][0]
        well = support[a][1]&support[b][1]
        assert not np.any((common&~well)|(well&~overlap))
        for region,possible in [('head',np.ones_like(w,bool)),('crown',crown)]:
            use = common&possible
            mass = w[use]
            row = dict(first=a,second=b,region=region,samples=int(use.sum()),mask=digest(use),
                       area=float(mass.sum()),mutual=float(w[possible&overlap].sum()),
                       facing=float(w[possible&well].sum()),channels={})
            for k,values in evidence[a][1].items():
                x,h,vv = [z[use] for z in values]
                y = evidence[b][1][k][0][use]
                row['channels'][k] = dict(paired=correlation(x,y,mass),same=correlation(x,x,mass),
                                          selfX=correlation(x,h,mass),selfY=correlation(x,vv,mass))
            out.append(row)
    return out


def run(name):
    comparison = BASE/name/'clay.glb'
    record = read(HERE/name/'coverage.json')
    assert sha(comparison)==record['glb']
    span = read(BASE/name/'report.json')['spanMm']
    v,t = Rig(comparison).parts['Skin']
    t = t[v[t,1].min(1)>-2.3*span]
    folder,_,_ = saved(name)
    portrait = original(folder,read(folder/'source.json'))
    _,center,scale = coordinates(portrait.points,span)
    portrait.cam = Camera(*center,scale,0.,0.)
    file = ROOT/'sources'/name/'front.png'
    doc = dict(surface=sha(comparison),portrait=sha(file),coverage=sha(HERE/name/'coverage.json'),
               sourceCode=sha(HERE/'detail.py'),sigmaMm=[.15,.4,1.5],sensitivityOffsetMm=.4,attempts={})
    for trial,path in sources(name):
        item = record['attempts'][trial]
        if item.get('colourBlocked',True) or (path/'geometry-only.json').exists():
            doc['attempts'][trial] = dict(excluded='colour review')
            print(name,trial,'excluded',flush=True)
            continue
        review = read(path/'review.json')
        assert item['review']==sha(path/'review.json') and item['sha256']==sha(plate(path))
        with Image.open(plate(path)) as im:
            assert not audit_pixels(im,review)['flags']
            cells = dict(zip(DENSE,review['cells'],strict=True))

            def image(key):
                if key=='portrait':
                    with Image.open(file) as img:
                        return np.asarray(img.convert('RGB'))
                return np.asarray(im.crop(cells[key]['crop']).convert('RGB'))

            panels = {'portrait':portrait}
            for k in DENSE:
                rgb = shrink(image(k))
                p = Panel(k,rgb,component(rgb.min(2)<220))
                p.cam = Camera(*item['views'][k]['pose'])
                panels[k] = p
            pairs = records(v,t,span,panels,image)
        doc['attempts'][trial] = dict(source=item['sha256'],pairs=pairs)
        for group in ('head','crown'):
            rows = [r for r in pairs if r['region']==group][1:9]
            print(name,trial,group,'ring median',*[round(np.median([r['channels'][k]['paired']
                          for r in rows if r['channels'][k]['paired'] is not None]),4)
                          for k in ('broad','mid','fine')],flush=True)
        save(HERE/name/'detail.json',doc)
    save(HERE/name/'detail.json',doc)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
