"""Measure all colour attempts on one frozen surface per subject, without using their maps."""
from common import HERE, CACHE, ROOT, BASE, read, save, sha, saved, np
from PIL import Image
import cv2
import sys
from clay import poles, registration
from clay.anchors import coordinates
from clay.observations import DENSE, checked
from clay.project import Camera, correspondences, outline
from clay.rig import Surface
from clay.verify import Rig
from turnaround.admit import identity
from turnaround.albedo import audit_pixels
from turnaround.sampling import survey, detail
from turnaround.capture import plate
from turnaround.cardinal import CHECK
from raster import raster, sample

PREVIOUS = HERE.parent/'76-coverage'


def sources(name):
    yield 'early', saved(name)[1]
    for folder in ('','diffuse','tent','balanced'):
        path = PREVIOUS/folder/name
        if (path/'sheet.json').exists():
            yield folder or 'steeper',path
    attempts = CACHE/'captures'
    for folder in sorted(attempts.glob('*/'+name)):
        if (folder/'sheet.json').exists() and (folder/'review.json').exists():
            yield folder.parent.name,folder


def probe(name,path,body,surface,exported,span):
    source = ROOT/'sources'/name
    sheet = plate(path)
    receipt = read(path/'sheet.json')
    ref = source/'front.png'
    if 'balanced.png' in receipt['inputs']:
        from turnaround.illumination import checked_conditioning
        ref = checked_conditioning(path/'balanced.png',source)
    if 'illumination.png' in receipt['inputs']:
        from turnaround.conditioning import conditioned
        ref = conditioned(ref,path)
    rec = read(path/'review.json')
    if checked(sheet,ref)!=rec['sha256']:
        raise ValueError('Different source plate')
    report = dict(sha256=sha(sheet),prompt=receipt['prompt'],inputs=receipt['inputs'],review=sha(path/'review.json'),
                  colourBlocked=bool(rec.get('blocked')),views={},duplicateChecks=[])
    panels = {}
    thumbs = {}
    with Image.open(sheet) as im:
        report['light'] = audit_pixels(im,rec)
        report['colourBlocked'] |= bool(report['light']['flags'])
        for key,cell in zip(DENSE,rec['cells'],strict=True):
            rgb = np.asarray(im.crop(cell['crop']).convert('RGB'))
            if cell['heads']!=1:
                raise ValueError('Missing or split view')
            o = poles.panel(key,rgb)
            panels[key] = o
            thumbs[key] = cv2.resize(o.image,(128,128),interpolation=cv2.INTER_AREA)
            report['views'][key] = dict(detail=detail(rgb),clipped=cell['clipped'])
    ref = panels['front']
    report['identity'] = identity(source/'front.png',(ref.points+.5)*4-.5,span)
    v,t = surface.smooth(body),surface.tri
    front = ref.points
    for key,o in panels.items():
        row = report['views'][key]
        result = registration.attach(o,body,surface,span)
        xy,_,_,_,_ = outline(o,v,t)
        xx,yy = xy.T
        err = abs(o.sdf[yy,xx]-.72)/o.cam.scale
        row.update(pose=o.cam.as_array().tolist(),scaleNative=4*o.cam.scale,registration=result,
                   contourMedian=float(np.median(err)),contourP95=float(np.percentile(err,95)))
        if key=='front':
            h,_,z = raster(o.cam.project(v),t,o.w,o.h)
            observed = front[CHECK]
            q = np.c_[observed,sample(z,observed)]
            sites = registration.rigid(o.cam).unproject(q)
        elif o.points is not None:
            h,_,z = raster(o.cam.project(v),t,o.w,o.h)
            loc = o.cam.project(sites)
            active = abs(sample(z,loc[:,:2])-loc[:,2]) < 2./o.cam.scale
            a = np.linalg.norm(loc[:,:2]-o.points[CHECK],axis=1)[active]/o.cam.scale
            if len(a):
                row['checkLandmarks'] = dict(count=int(len(a)),medianMm=float(np.median(a)),
                                              p95Mm=float(np.percentile(a,95)))
    angles = np.array([panels[k].cam.yaw for k in DENSE[:8]])
    report['ring'] = dict(azimuth=(-angles%360).round(2).tolist(),steps=((angles-np.roll(angles,-1))%360).round(2).tolist(),
        error=(((angles+np.arange(8)*45+180)%360)-180).round(2).tolist())
    for i,k in enumerate(DENSE[:8]):
        others = [j for j in DENSE[:8] if j!=k]
        def norm(key):
            frame = cv2.cvtColor(thumbs[key],cv2.COLOR_RGB2GRAY).astype(float)
            return (frame-frame.mean())/max(1.,frame.std())
        similar = max((float(np.mean(norm(k)*norm(j))),j) for j in others)
        report['duplicateChecks'].append(dict(view=k,nearest=similar[1],standardizedCorrelation=similar[0]))
    v,t = exported
    t = t[v[t,1].min(1)>-2.3*span]
    report['coverage'] = survey(v,t,span,panels)
    return report


def run(name):
    old = BASE/name
    span = read(old/'report.json')['spanMm']
    cage = CACHE/name/'legacy/cage.npz'
    if sha(cage)!=read(CACHE/name/'legacy/report.json')['cage']:
        raise ValueError('Different comparison cage')
    body = np.load(cage)['body']
    surface = Surface(body)
    mesh = Rig(old/'clay.glb').parts['Skin']
    report = dict(glb=sha(old/'clay.glb'),cage=sha(cage),attempts={})
    for key,path in sources(name):
        print(name,key,flush=True)
        try:
            row = probe(name,path,body,surface,mesh,span)
            report['attempts'][key] = row
            print('blocked',row['colourBlocked'],row['ring'],
                  [round(row['views'][k]['pose'][4],1) for k in ('above','below')],
                  {k:round(v['fraction'],3) for k,v in row['coverage'].items()},flush=True)
        except ValueError as exc:
            print(key,'failed',exc,flush=True)
            report['attempts'][key] = dict(failed=str(exc),receipt=read(path/'sheet.json'))
        save(HERE/name/'coverage.json',report)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
