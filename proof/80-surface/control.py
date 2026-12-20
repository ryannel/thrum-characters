"""Known surface and literal input round trip, without optimisation or smoothing."""
from scan import *
from depth.rays import interior,digest
from clay.score import angular_error,windows
from raster import raster
from depth.palette import decode
from clean import ranges,norm
from sky import read_mesh


def errors(a,m):
    r=a[m]
    x=np.abs(r[np.isfinite(r)])
    return dict(pixels=int(len(r)),missing=int(len(r)-len(x)),
                median=float(np.median(x)),p95=float(np.percentile(x,95)),maximum=float(x.max()))


def check(v,t,o,regions):
    hit,bar,z=o.render(v,t)
    a,normal_valid=angular_error(o,(v,t),hit,bar)
    delta=np.where(hit>=0,z-o.z,np.nan)
    result=dict(vertices=len(v),triangles=len(t),positions=digest(v),indices=digest(t),regions={})
    for key,mask in regions.items():
        d=errors(delta,mask&o.valid)
        n=errors(a,mask&normal_valid)
        result['regions'][key]=dict(depth=d,normal=n)
    return result


def repeat(o,z):
    v,t=mesh(z,o.valid,o.camera)
    p,q=mesh(z,o.valid,o.camera)
    assert np.array_equal(v,p) and np.array_equal(t,q)
    del p,q
    # Export positions and triangles, read back before testing the projection.
    np.savez(CACHE/'literal.npz',v=v,t=t)
    with np.load(CACHE/'literal.npz') as data:
        assert np.array_equal(v,data['v']) and np.array_equal(t,data['t'])
        return data['v'],data['t']


def run(s):
    o=measurement(s.native,'front',s.raw,normals=True)
    mask=interior(o.valid)
    rois=dict(all=np.ones_like(mask),interior=mask)
    for k,item in windows(o,s.fixture,s.domain('front')[0]).items():
        if item:
            _,box,m=item
            roi=np.zeros_like(mask)
            roi[box]=m
            rois[k]=roi
    limits=read(ROOT/'proof/78-depth/control/precision.json')['front']
    doc=dict(camera=o.camera.record(),evidence=s.raw['views']['front']['pack'],limits=limits,stages={})
    raw=repeat(o,o.z)
    result=check(*raw,o,rois)
    del raw
    doc['stages']['literal']=result
    print('Literal',result['regions']['all'],result['regions']['interior'])
    err=result['regions']['interior']['depth']
    assert not err['missing'] and err['maximum']<limits['tolerance']
    # Path independence of the slopes. A nonzero circulation means no
    # single grid has those four trapezoid-averaged edge increments.
    n=o.normal
    ok=(n[...,2]>.5)&mask
    g=n[...,:2]*np.float32([-1,1])/np.maximum(n[...,2,None],.01)/o.camera.scale
    dx=(g[:,:-1,0]+g[:,1:,0])*.5
    dy=(g[:-1,:,1]+g[1:,:,1])*.5
    curl=dx[:-1]+dy[:,1:]-dx[1:]-dy[:,:-1]
    measured=ok[1:,1:]&ok[:-1,:-1]&ok[1:,:-1]&ok[:-1,1:]
    doc['circulationMm']=errors(curl,measured)
    print('Circulation',doc['circulationMm'])
    trials=CACHE/'front-trials.json'
    for item in (read(trials)['steps'] if trials.exists() else []):
        if item.get('stamp'):
            continue
        v,t=read_mesh(item['key'],item['count'])
        row=check(v,t,o,rois)
        doc['stages'][item['title']]=row
        print(item['title'],row['regions']['all'])
    rgb=np.array(Image.open(ROOT/'sources'/s.name/'depth.png').convert('RGB'))
    col=int(round(o.camera.offset[0]))
    y=np.arange(244,262)
    doc['pixelTrace']=dict(x=col,y=y,rgb=rgb[y,col],old=o.z[y,col],continuous=ranges(s,o)[y,col])
    save(OUT/'roundtrip.json',doc)


if __name__=='__main__':
    run(inputs(sys.argv[1]))
