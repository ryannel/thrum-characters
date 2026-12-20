"""Check the colour of the same visible surface from two cameras.

Restrict this diagnostic to admissible sheets. Neither the old rejected plate
nor the provisional colour plates are read as pigment. No image adjustments.
"""
import cv2
import sys
from PIL import Image
from common import HERE, BASE, read, save, sha, np
from coverage import sources
from clay.observations import Panel, component, shrink, DENSE
from clay.project import Camera
from clay.verify import Rig
from depth.rays import face_geometry
from turnaround.albedo import audit_pixels
from turnaround.sampling import visible
from turnaround.capture import plate
from raster import sample


def percentiles(x,w):
    order = np.argsort(x)
    curve = np.cumsum(w[order])
    return np.interp([.05,.5,.95],curve/curve[-1],x[order]).tolist()


def overlap(v,t,panels,span):
    n,area = face_geometry(v,t)
    weights = area.repeat(3)/3.
    points = ((v[t]+v[t].mean(1)[:,None,:])*.5).reshape(-1,3)
    support = visible(v,t,n,panels)
    values = {}
    for key,o in panels.items():
        # A low-pass in linear light reduces sensitivity to compression and hair.
        # Only the quarter grid from coverage.py is sampled.
        rgb = o.image.astype('f')/255.
        linear = np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
        luma = (linear@np.array([.2126,.7152,.0722],dtype='f'))
        sigma = .024*span*o.cam.scale
        low = cv2.GaussianBlur(luma,(0,0),sigma)
        uv = o.cam.project(points)[:,:2]
        inside = sample(o.sdf,uv)>3*sigma
        use = support[key][1]&inside
        values[key] = (use,np.log2(np.maximum(1.e-6,sample(low,uv))))
    around = DENSE[:8]
    pairs = list(zip(around,around[1:]+around[:1]))
    pairs.extend((a,b) for a in ('above','below') for b in around)
    rows = []
    for a,b in pairs:
        use = values[a][0]&values[b][0]
        w = weights[use]
        row = dict(first=a,second=b,areaMm2=float(w.sum()),samples=int(use.sum()))
        if w.sum()>0:
            ev = (values[b][1]-values[a][1])[use]
            row['signedEV'] = percentiles(ev,w)
            row['absoluteEV'] = percentiles(abs(ev),w)
        rows.append(row)
    return rows


def run(name):
    study = read(HERE/name/'coverage.json')
    path = BASE/name/'clay.glb'
    assert sha(path)==study['glb']
    v,t = Rig(path).parts['Skin']
    span = read(BASE/name/'report.json')['spanMm']
    t = t[v[t,1].min(1)>-2.3*span]
    output = dict(surface=sha(path),poses=sha(HERE/name/'coverage.json'),
                  percentiles=[5,50,95],sigmaMm=.024*span,attempts={})
    for trial,folder in sources(name):
        item = study['attempts'][trial]
        if item.get('colourBlocked',True) or (folder/'geometry-only.json').exists():
            output['attempts'][trial] = dict(excluded='colour review')
            continue
        review = read(folder/'review.json')
        assert item['review']==sha(folder/'review.json') and item['sha256']==sha(plate(folder))
        panels = {}
        with Image.open(plate(folder)) as im:
            assert not audit_pixels(im,review)['flags']
            for key,cell in zip(DENSE,review['cells'],strict=True):
                rgb = shrink(np.asarray(im.crop(cell['crop']).convert('RGB')))
                obj = Panel(key,rgb,component(rgb.min(2)<220))
                obj.cam = Camera(*item['views'][key]['pose'])
                panels[key] = obj
        rows = overlap(v,t,panels,span)
        output['attempts'][trial] = dict(pairs=rows)
        ring = np.array([x['absoluteEV'][1] for x in rows[:8]])
        print(name,trial,'medians on ring, EV',ring.round(3),np.median(ring),flush=True)
    save(HERE/name/'photometry.json',output)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
