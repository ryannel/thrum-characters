"""Estimate field precision from unmodified source pairs. Never read a solution."""
from common import HERE, CACHE, read, save, sha, np
from data import paths
from fields import native
from base import unit,normals
from clay import registration
from clay.observations import DENSE
from clay.rig import Surface
from depth.rays import smooth_image, digest
from raster import interp, sample
from turnaround.fields import measurement,distribution

RADII = dict(depth=0.,local=.096,fine=.024)
FACTOR = 1.96/(.67448975*np.sqrt(2))


def bands(error,valid,pitch):
    for k,r in RADII.items():
        yield k, (error-smooth_image(error,valid,r*pitch)) if r else error


def describe(a):
    return dict(**distribution(abs(a)),medianSigned=float(np.median(a)))


def repeatability(name,span,cohorts=('alternative','repeat')):
    one,two = (native(name,x) for x in cohorts)
    records = [read(folder/'registration.json') for folder in (one,two)]
    if (records[0]['inputs']['sheet']!=records[1]['inputs']['sheet'] or
            records[0]['inputs']['depth']==records[1]['inputs']['depth']):
        raise ValueError('Expected independent depth responses to the same approved sheet')
    data = {}
    for key in DENSE:
        k = 'atlasFront' if key=='front' and 'atlasFront' in records[0]['views'] else key
        a,b = measurement(one,k),measurement(two,k)
        if a.camera.record()!=b.camera.record():
            raise ValueError('Different repeat cameras')
        valid = a.valid&b.valid
        fields = {band:describe(v[valid]) for band,v in bands(a.z-b.z,valid,a.camera.scale*span)}
        data[key] = dict(one=int(a.valid.sum()),two=int(b.valid.sum()),common=int(valid.sum()),
                         mask=digest(valid),**fields)
        print('repeat',key,np.round([fields[k]['median'] for k in RADII],4),flush=True)
    return data


def cross(name,cohort='alternative'):
    """Transport deviations to normals at identical fixed surface samples."""
    folder,_,_,cal = paths(name,cohort)
    body,_,_,panels,report = registration.load(folder,cal)
    s = Surface(body)
    span = report['span']
    v = s.smooth(body)
    t = registration.head_triangles(v,s.tri,span)
    normal = normals(v,t)
    metrics = {}
    for k in DENSE[:8]:
        key = 'atlasFront' if k=='front' and 'atlasFront' in panels else k
        view = registration.metric_view(key,panels[key],report['views'][key])
        hit,bar,z = view.render(v,t)
        ok = view.valid&(hit>=0)
        values = {label:np.where(ok,field,0.) for label,field in bands(view.z-z,ok,view.camera.scale*span)}
        metrics[k] = (view,hit,bar,z,ok,values)
    pairs = {}
    for i in range(0,8,2):
        akey = DENSE[i]
        a,h,b,z,ok,af = metrics[akey]
        n = unit(interp(normal,t,h[ok],b[ok]))
        p = interp(v,t,h[ok],b[ok])
        nx = n@a.camera.R[2]
        for j in ((i-1)%8,i+1):
            bkey = DENSE[j]
            other,_,_,surface,valid,bf = metrics[bkey]
            ny = n@other.camera.R[2]
            x,y,d = other.camera.project(p).T
            uv = np.c_[x,y]
            cutoff = 1./other.camera.scale
            common = ((nx>=.5)&(ny>=.5)&(x>=0)&(y>=0)&(x<surface.shape[1]-1)&(y<surface.shape[0]-1)
                    &(sample(valid.astype('f'),uv)>.999)&(abs(sample(surface,uv)-d)*ny<cutoff))
            vals = {k:describe((nx*af[k][ok]-ny*sample(bf[k],uv))[common]) for k in RADII}
            label = akey+'-'+bkey
            print('cross',label,np.round([vals[k]['median'] for k in RADII],4),flush=True)
            pairs[label] = dict(shared=int(common.sum()),possible=len(common),domain=digest(common),**vals)
    return pairs,span


def measure(*,wide=False):
    name = 'orla'
    cohorts = ('wide','wide-repeat') if wide else ('alternative','repeat')
    pairs,span = cross(name,cohorts[0])
    repeated = repeatability(name,span,cohorts)
    limits = {}
    for key,radius in RADII.items():
        def typical(set_):
            return float(np.median([r[key]['median'] for r in set_.values()]))
        rep,other = typical(repeated),typical(pairs)
        mm = min(rep,other)*FACTOR
        if not 0<mm<span:
            raise ValueError('Unusable source noise estimate')
        limits[key] = dict(sigmaSpan=radius,repeatMedianMm=rep,crossMedianMm=other,
                           toleranceSpan=float(mm/span),toleranceMm=float(mm))
    report = dict(source=name,span=span,normalScale=float(FACTOR),protocol=sha(HERE/'protocol.md'),
        cameras={cohort:sha(paths(name,cohort)[3]/'cameras.json') for cohort in cohorts},
        maps={cohort:read(native(name,cohort)/'registration.json')['inputs']['depth']
                for cohort in cohorts},repeat=repeated,cross=pairs,limits=limits)
    print(limits,flush=True)
    if wide:
        report.update(followUp=sha(HERE/'range-protocol.md'),scoring=False,
                      frozenTolerances=sha(HERE/'tolerances.json'))
        save(HERE/'range-noise.json',report)
    elif (HERE/'tolerances.json').exists():
        if report!=read(HERE/'tolerances.json'):
            raise ValueError('Recomputed calibration differs from sealed tolerances')
        print('Original tolerances reproduced',sha(HERE/'tolerances.json'))
    else:
        save(HERE/'tolerances.json',report)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wide',action='store_true',help='Measure the separate expanded-depth pair')
    measure(**vars(parser.parse_args()))
