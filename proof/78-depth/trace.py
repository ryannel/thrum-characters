"""Re-run the unchanged study 75 objective, recording each surface and camera."""
import argparse
from common import BASE, HERE, CACHE, ROOT, read, save, sha, saved, np
from scipy.ndimage import gaussian_filter1d
from clay.fit import solve
from clay.rig import Surface,template
from clay.verify import Rig
from clay.project import Camera
from clay.camera_fit import original
from clay.observations import all_views
from clay.anchors import coordinates
from multifit import depth_axis
from raster import raster, sample
from PIL import Image

# Exact old discrete ruler, including strict support and the ten 0.2 mm rows.
HEIGHTS = [5,12,19,26,31,35,37]
BOUNDS = [14,17,21,24,25,25,25]
X = np.arange(-180,180)/5
Y = np.arange(-50,280)/5
XX,YY = np.meshgrid(X,-Y)
GRID = np.stack((XX,YY,np.zeros_like(XX)),-1)


def sections(depth):
    rows = []
    for y,r in zip(HEIGHTS,BOUNDS):
        ix = abs(X)<r
        x = X[ix]
        d = gaussian_filter1d(depth[5*y+45:5*y+55,ix].mean(0),3.)
        z = d-np.linspace(d[0],d[-1],len(x))
        ids = np.flatnonzero(z>z.max()*.5)
        rows.append(dict(below=y,halfChord=r,width=float(np.ptp(x[ids])) if len(ids) else 0.,
                         height=float(z.max()),area=float(z.sum()/5)))
    return rows


def surface(v,t):
    _,_,z = raster(Camera(180,50,5,0,0).project(v),t,len(X),len(Y))
    return sections(z)


def profile(mesh):
    return [round(row['width'],2) for row in mesh]


def analyse(name,ablate):
    folder,atlas,fields = saved(name)
    panels,_,m = all_views(folder)
    portrait = original(folder,m)
    span = m['recipe']['pupilSpanMm']
    kind = 'disabled' if ablate else 'legacy'
    root = CACHE/name/kind
    root.mkdir(exist_ok=True,parents=True)
    results = dict(inputs=m['inputs'],review=m['review'],spanMm=span,ablateDepth=ablate,
                   originalGlb=sha(BASE/name/'clay.glb'),sections={},calibration={})
    measured = results['sections']
    for label,obs,file,crop in [
            ('portrait',portrait,ROOT/'sources'/name/'depth.png',(0,0)),
            ('turnaround',panels['front'],fields/'depth.png',read(atlas/'review.json')['cells'][0]['crop'][:2])]:
        _,center,px = coordinates(obs.points,span)
        xy = Camera(*center,px,0.,0.).project(GRID)[...,:2]
        native = (xy+.5)*4-.5+crop
        a,b = np.floor(native.min((0,1))-2).astype(int)
        c,d = np.ceil(native.max((0,1))+2).astype(int)
        with Image.open(file) as im:
            cut = np.asarray(im.crop((a,b,c,d)).convert('RGB'))
        measured[label+' native'] = sections(sample(depth_axis(cut),native-[a,b]))
        measured[label+' packed'] = sections(sample(obs.depth,xy))
    body = template(m['recipe'])
    s = Surface(body)
    measured['template'] = surface(s.smooth(body),s.tri)
    def trace(label,v,t,views):
        measured[label] = surface(v,t)
        if label.startswith(('landmarks','cameras')):
            results['calibration'][label] = {k:o.cam.as_array() for k,o in views.items()}
        if label.startswith('cameras') or label=='landmarks':
            for key in ('front','atlasFront'):
                o = views[key]
                if o.depth is not None:
                    measured[label+' '+key] = sections(sample(o.depth,o.cam.project(GRID)[...,:2]))
        print(name,kind,label,profile(measured[label]),flush=True)
    path = root/'clay.glb'
    report = solve(folder,path,bundle_fit=True,final=True,photo_angles=True,
                   ablate_depth=ablate,save_cage=True,trace=trace)
    save(root/'report.json',report)
    measured['GLB'] = surface(*Rig(path).parts['Skin'])
    results.update(sha256=sha(path),objective=report['result'],initial=report['start'],
                   stages={k:v for k,v in report.items() if k.endswith('Search')},
                   depthFits=[dict(spacing=row['spacingInSpans'],views=row['views']) for row in report['volume']])
    save(HERE/name/(kind+'-trace.json'),results)
    print(name,kind,results['sha256'],{k:profile(v)[2] for k,v in measured.items()},flush=True)
    if not ablate and results['originalGlb']!=results['sha256']:
        raise AssertionError('Check replay against saved GLB')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name')
    cli.add_argument('--no-depth',action='store_true')
    arg = cli.parse_args()
    analyse(arg.name,arg.no_depth)
