"""Check actual native foreground membership for one common depth per source ray."""
from common import HERE, ROOT, CACHE, read, save, sha, np
from time import monotonic
from collections import Counter
import cv2
import sys
from pathlib import Path
from PIL import Image
from depth.rays import interior,digest
from depth.intervals import Cells,locate
from clay.observations import component,DENSE
from clay.score import windows
from experiment import FREEZE,verify
from render import Source
from turnaround.capture import plate
from turnaround.fields import measurement
from outline_check import MARGIN,GROUPS
from scale_control import draw
from subpixel import coverage
from control import ellipsoid
import body
import free

MODES = ('sampling','free','bounded')
QUERIES = [(mode,tag) for mode in MODES for tag in reversed(GROUPS)]
BLOCK = 65536


def meta():
    return dict(design=sha(FREEZE),protocol=sha(HERE/'cells-protocol.md'),program=sha(Path(__file__)),
          code={p:sha(ROOT/'pipeline/depth'/p) for p in ('peers.py','intervals.py','intervals.cpp')},
          groups=GROUPS,marginPixels=MARGIN,block=BLOCK,levels=32,budget=4096)


def grid(cameras,masks,tolerance):
    def make(extra):
        return {k:Cells.from_mask(cameras[k],masks[k],pixels=MARGIN,margin=extra) for k in DENSE}
    return {'sampling':make(0.),'free':make(tolerance)}


def storage(name,kind,key):
    return CACHE/name/'cells'/kind/(key+'.npz')


def measure(mode,source,pixels,group,lower,upper):
    z = np.full(len(pixels),np.nan)
    bounds = None if mode!='bounded' else np.column_stack((lower,upper))
    state,found = locate(source,pixels,group,bounds)
    z[state==1] = found[state==1]
    z[state==0] = np.inf
    return z


def confirm(mode,camera,points,group,lower,upper,z):
    ok = np.isfinite(z)
    if mode=='bounded':
        assert np.all(z[ok]>=lower[ok]) and np.all(z[ok]<=upper[ok])
    if not ok.any():
        return
    q = camera.unproject(np.column_stack((points[ok],z[ok])))
    for c in group:
        assert c.contains(q).all()


def query(key,view,domain,targets,tolerance,*,previous=None):
    """Reuse only a positive, constructive witness when constraints relax."""
    y,x = np.nonzero(domain)
    points = np.column_stack((x,y)).astype(float)
    valid = view.valid[y,x]
    values = view.z[y,x].astype(float)
    count = len(x)
    saved,descriptions,states = {},{},{}
    reuse = np.full(count,np.nan)
    strict = None
    for mode,tag in QUERIES:
        label = mode+'-'+tag
        group = [targets['sampling' if mode=='sampling' else 'free'][j] for j in GROUPS[tag] if j!=key]
        if tag=='all':
            reuse = strict.copy() if mode=='free' else np.full(count,np.nan)
        include = valid if mode=='bounded' else np.ones(count,bool)
        need = np.flatnonzero(include&~np.isfinite(reuse))
        data = np.empty(len(need)) if previous is None else previous[label]
        assert len(data)==len(need)
        for start in range(0,len(data),BLOCK):
            sl = slice(start,min(start+BLOCK,len(data)))
            take = need[sl]
            pts = points[take]
            if mode=='bounded':
                lo,hi = values[take]-tolerance,values[take]+tolerance
            else:
                lo=hi=None
            if previous is None:
                data[sl] = measure(mode,view.camera,pts,group,lo,hi)
            else:
                confirm(mode,view.camera,pts,group,lo,hi,data[sl])
        reuse[need] = data
        if mode=='sampling' and tag=='all':
            strict = reuse.copy()
        ok = np.isfinite(reuse)
        state = np.where(include,np.where(ok,1,np.where(np.isposinf(reuse),0,-1)),-2).astype('b')
        descriptions[label] = dict(probe=len(data),reused=int(include.sum())-len(data),
              hit=int(ok.sum()),impossible=int((state==0).sum()),omitted=int((state==-2).sum()),
              unresolved=int((state==-1).sum()),validRejected=int(((state==0)&valid).sum()),digest=digest(state))
        assert not (ok&~include).any()
        assert sum(descriptions[label][k] for k in ('hit','impossible','omitted','unresolved'))==count
        if previous is not None:
            states[label] = state
        else:
            saved[label] = data
    return descriptions,saved,states


def compare_groups(states,valid):
    result = {}
    for key in GROUPS:
        s,f,b = [states[mode+'-'+key] for mode in MODES]
        assert (b[~valid]==-2).all() and (b[valid]!=-2).all()
        assert not ((f==0)&((b==1)|(s==1))).any()
        result[key] = dict(valid=int(valid.sum()),
           silhouetteAlone=int(((f==0)&valid).sum()),
           rangeOnly=int(((f==1)&(b==0)).sum()),
           samplingWitness=int(((s==1)&(b==0)).sum()),
           uncertainFree=int(((f==-1)&(b==0)).sum()),
           boundedRejected=int((b==0).sum()),boundedUnknown=int((b==-1).sum()),
           boundedWitness=int((b==1).sum()))
        q = result[key]
        assert q['valid']==sum(q[k] for k in ('boundedRejected','boundedUnknown','boundedWitness'))
        assert q['rangeOnly']+q['uncertainFree']+int(((f==0)&(b==0)).sum())==q['boundedRejected']
    return result


def control():
    cases = {}
    cases['solid'] = (*ellipsoid(500,[0.,0.,0.],[68.,108.,91.],roll=7.),2.)
    _,_,t,_,_,v,_=free.problem()
    used,inv = np.unique(t,return_inverse=True)
    cases['head'] = v[used],inv.reshape(t.shape),2.
    cases['body'] = (*body.dressed(),350.)
    report = meta()
    report['projection'] = sha(HERE/'subpixel.py')
    report['centreOnly'] = sha(HERE/'control/cells-centres.json')
    report['cases'] = {}
    for item,(v,t,scale) in cases.items():
        v = v-.5*(v.min(0)+v.max(0))
        views = {}
        for i,k in enumerate(DENSE):
            yaw,pitch = ((-45*i,0.) if i<8 else ((0.,72.) if i==8 else (0.,-61.)))
            views[k] = draw(v,t,k,yaw,pitch,0.,scale)
        tolerance = 0.
        occupied = {k:coverage(o.camera.project(v),t,o.foreground) for k,o in views.items()}
        targets = grid({k:o.camera for k,o in views.items()},occupied,tolerance)
        rec = report['cases'][item] = dict(goal=digest(v),triangles=digest(t),scale=scale,cameras={})
        rec['support'] = {k:dict(foreground=digest(o.foreground),occupied=digest(occupied[k]),
                  centres=int(o.foreground.sum()),cells=int(occupied[k].sum())) for k,o in views.items()}
        for k,o in views.items():
            a,data,_ = query(k,o,o.valid,targets,tolerance)
            b,_,_ = query(k,o,o.valid,targets,tolerance,previous=data)
            assert a==b
            rec['cameras'][k] = a
        for mode in MODES:
            total = Counter()
            for data in rec['cameras'].values():
                q = data[mode+'-all']
                total.update({key:q[key] for key in ('hit','impossible','unresolved')})
            print(item,mode,total,flush=True)
    save(HERE/'control/cells.json',report)
    for case in report['cases'].values():
        for q in case['cameras'].values():
            assert all(not (d['impossible'] or d['unresolved']) for d in q.values())


def checked(name,kind,*,replay=False):
    s = Source(name,kind)
    keys = dict(zip(DENSE,s.ring,strict=True))
    assert sha(plate(s.atlas))==s.raw['inputs']['sheet']
    masks = {}
    with Image.open(plate(s.atlas)) as img:
        for k,r in zip(DENSE,read(s.atlas/'review.json')['cells'],strict=True):
            masks[k] = component(np.asarray(img.crop(r['crop']).convert('RGB')).min(2)<220)
            assert digest(interior(masks[k]))==s.raw['views'][keys[k]]['source']
    tolerance = read(HERE/'tolerances.json')['limits']['depth']['toleranceSpan']*s.fixture.span
    targets = grid({k:s.camera(key) for k,key in keys.items()},masks,tolerance)
    if s.close:
        keys['portrait'] = 'front'
    dest = HERE/name/(kind+'-cells.json')
    report = dict(**meta(),source=sha(s.native/'registration.json'),cameras=sha(s.cal/'cameras.json'),
                  tolerance=tolerance,views={})
    for k,key in keys.items():
        start = monotonic()
        o = measurement(s.native,key,s.raw)
        domain,valid,_ = s.domain(key)
        assert np.array_equal(valid,o.valid)
        path = storage(name,kind,k)
        if not replay:
            tested,data,_ = query(k,o,domain,targets,tolerance)
            path.parent.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(path,**data)
            del data
        with np.load(path,allow_pickle=False) as rec:
            counts,_,states = query(k,o,domain,targets,tolerance,previous=rec)
        if not replay:
            assert counts==tested
        row = report['views'][k] = dict(key=key,archive=sha(path),domain=digest(domain),mask=digest(valid),
             interior=int(domain.sum()),valid=int(valid.sum()),measures=counts,
             groups=compare_groups(states,valid[domain]),regions={})
        ids = np.full(domain.shape,-1,np.int32)
        ids[domain] = np.arange(int(domain.sum()))
        for label,region in windows(o,s.fixture,domain).items():
            if region is None:
                continue
            _,box,m = region
            ind = ids[box][m]
            assert (ind>=0).all()
            row['regions'][label] = compare_groups({j:q[ind] for j,q in states.items()},valid[box][m])
        print(name,kind,k,round(monotonic()-start,1),'sec',row['groups']['all'],flush=True)
        if not replay:
            save(dest,report)
    if replay:
        assert read(dest)==report


if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        if arg=='control':
            control()
        elif not arg.startswith('--'):
            checked(*arg.split('/'),replay='--replay' in sys.argv)
