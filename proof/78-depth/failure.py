"""Small, source-linked regression strip and causal diagnostics. Evaluation only."""
from common import HERE, CACHE, ROOT, BASE, read, save, sha, saved, np
from trace import HEIGHTS,BOUNDS,GRID,X,Y,sections,profile
from fields import native
from data import paths
from clay import registration
from clay.rig import Surface,template
from clay.verify import Rig
from clay.project import Camera
from raster import raster,sample
from turnaround.fields import measurement
from scipy.ndimage import gaussian_filter1d
from depth.consistency import compare
import sys


def depths(v,t):
    return raster(Camera(180,50,5,0,0).project(v),t,len(X),len(Y))[2]


def run(name):
    source,_,_,cal = paths(name,'saved')
    body,p,points,panels,report = registration.load(source,cal)
    raw = template(read(source/'source.json')['recipe'])
    primary,scaffold,_ = registration.initial(panels,points,read(source/'source.json')['recipe'])
    delta = primary-raw
    assert np.max(abs(delta[:,2]))==0
    fields = {}
    for k,obs in [('template',raw),('onlyX',raw+delta*[1,0,0]),('onlyY',raw+delta*[0,1,0]),
                  ('landmarks',primary),('cameraScaffold',body)]:
        fields[k] = depths(scaffold.smooth(obs),scaffold.tri)
    for label in ('legacy','disabled'):
        fields[label] = depths(*Rig(CACHE/name/label/'clay.glb').parts['Skin'])
    for key in ('front','atlasFront'):
        view = measurement(native(name,'saved'),key)
        uv = view.camera.project(GRID)[:,:,:2]
        good = sample(view.valid.astype('f'),uv)>.999
        if not all(good[5*y+45:5*y+55,abs(X)<r].all() for y,r in zip(HEIGHTS,BOUNDS)):
            raise ValueError('Missing source pixels in the study strip')
        fields[key] = sample(view.z,uv)
    cut = (abs(X)<21.)
    row = np.s_[140:150,cut]
    result = dict(source=sha(cal/'cameras.json'),portrait=report['inputs']['front'],xMm=X[cut].round(1),
                  ruler=dict(below=19,pupilSpan=report['span'],sigmaMm=.6,chord=21,dx=.2),
                  gridRows=Y[140:150],stages={})
    for key,z in fields.items():
        trace = sections(z)
        line = z[row].mean(0)
        filtered = gaussian_filter1d(line,3.)
        a = filtered-np.linspace(filtered[0],filtered[-1],len(line))
        result['stages'][key] = dict(section=trace[2],widths=profile(trace),rawMm=line.round(5),reliefMm=a.round(5))
        print(name,key,profile(trace),round(trace[2]['height'],2))
    check = read(HERE/name/'legacy-trace.json')['sections']
    for k,old in [('front','portrait native'),('atlasFront','turnaround native'),('landmarks','landmarks'),('legacy','GLB')]:
        assert np.isclose(result['stages'][k]['section']['width'],check[old][2]['width'])
    # Measure all maps at points of the *same* pre-fit transverse section.
    # This evidence is not used to fit a candidate or calculate its grade.
    _,_,_,panels,report = registration.load(source,cal)
    base = scaffold.smooth(body)
    t = registration.head_triangles(base,scaffold.tri,report['span'])
    pick = np.s_[145,75:286:15]
    xyz = GRID[pick].copy()
    xyz[:,2] = fields['cameraScaffold'][pick]-80.
    maps = [registration.metric_view(k,panels[k],report['views'][k]) for k in ('front','atlasFront','left','right')]
    result['cameras'] = {}
    for a in maps:
        xy = a.camera.project(xyz)
        h,_,d = a.render(base,t)
        keep = (abs(sample(d,xy[:,:2])-xy[:,2]) < 2./a.camera.scale)&(sample(a.valid.astype('f'),xy[:,:2])>.999)
        pos = xy[keep,:2]
        delta = sample(a.z,pos)-xy[keep,2]
        contradictions = {}
        for b in maps:
            if a is b:
                continue
            violation,covered,gap = compare(a,b)
            def retrieve(values):
                out = np.zeros_like(d)
                out[a.valid] = values
                return sample(out,pos).round(3)
            contradictions[b.name] = dict(violation=retrieve(violation),overlap=retrieve(covered))
        result['cameras'][a.name] = dict(xMm=xyz[keep,0],heightToAdd=delta.round(3),peers=contradictions)
    save(HERE/name/'section.json',result)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
