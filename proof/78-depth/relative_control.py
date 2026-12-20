"""Use the coupled range/relief operator on independent head and body controls."""
from common import ROOT,read,sha,save,np
from control import head,DEST,MAIN,score,roundtrip
from body import problem
from depth import fusion,relative
from depth.rays import digest
from depth.evaluate import all_pass

FOLDER = DEST/'relative'


def solve(v,t,views,maps,*,iterations,settings=None,robust_cells=True):
    pitch = np.median([1./o.camera.scale for o in views])
    width = 2.*pitch if settings is None else settings.width
    precision = relative.Precision(width,((4.*pitch,pitch),(pitch,pitch/2.)),robust_cells=robust_cells)
    p = v.copy()
    history = []
    for _ in range(iterations):
        step,stats = relative.increment(p,t,views,maps,precision,rtol=1.e-6)
        delta = fusion.apply(maps,step)
        stats['maxStep'] = float(np.linalg.norm(delta,axis=1).max())
        history.append(stats)
        p += delta
        if stats['maxStep']==0.:
            break
    return p,history


def body():
    v,t,captures,maps,report,ids,axes,amplitudes,_,_ = problem()
    path = DEST/'body-precision.json'
    fixed = read(path)
    assert digest(v)==fixed['start'] and digest(t)==fixed['triangles'] and digest(ids)==fixed['controls']
    assert {k:o.record() for k,o in captures.items()}==fixed['views']
    report['precision'] = sha(path)
    for name,group in [('four',MAIN),('five',(*MAIN,'extra')),('mixed',tuple(captures))]:
        use = [captures[k] for k in group]
        p,history = solve(v,t,use,maps,iterations=9)
        (out,tri),code = roundtrip('relative-body-'+name,p*1000.,t)
        out *= .001
        result = score(out,tri,captures.values(),fixed['limits'])
        delta = np.sum(axes[ids]*(out[ids]-v[ids]),axis=1)
        report['fits'][name] = dict(export=code,rays=result,recovered=delta[-2:],
                                    peak=[r['maxStep'] for r in history])
        print(name,delta[-2:],{k:r['depth']['agreeing']-r['depth']['valid'] for k,r in result.items()})
    save(FOLDER/'body.json',report)
    for name,group in [('four',MAIN),('five',(*MAIN,'extra')),('mixed',tuple(captures))]:
        result = report['fits'][name]
        assert all_pass(result['rays'],group)
        assert all((k in group)==row['depth']['passed'] for k,row in result['rays'].items())
        desired = amplitudes[-2:]*np.array(['extra' in group,'close' in group])
        assert np.max(abs(result['recovered']-desired))<1.e-6


if __name__=='__main__':
    print('Operator',sha(ROOT/'pipeline/depth/relative.py'))
    FOLDER.mkdir(exist_ok=True)
    head(solver=solve,dest=FOLDER,prefix='relative-')
    assert read(FOLDER/'precision.json')==read(DEST/'precision.json')
    body()
