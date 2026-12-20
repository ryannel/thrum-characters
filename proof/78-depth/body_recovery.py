"""Second, measured-precision replay of the full-body experiment in metres."""
from common import ROOT,CACHE,read,sha,save,np
from body import problem
from control import MAIN,DEST,precision,score,roundtrip
from depth.rays import digest
from depth.optimize import solve
from depth.evaluate import all_pass


def run():
    v,t,captures,maps,report,ids,axes,amplitudes,target,hidden = problem()
    previous = read(DEST/'transfer/body.json')
    assert all(report[k]==previous[k] for k in ('units','scale','vertices','unknowns','hitsAtObliqueAndClose'))
    info = dict(goal=digest(target),start=digest(v),triangles=digest(t),controls=digest(ids),
                limits=precision(target,t,captures.values(),metres_per_unit=1.),
                views={k:o.record() for k,o in captures.items()})
    file = DEST/'body-precision.json'
    if file.exists():
        assert read(file)==info
    else:
        save(file,info)
    print('Measured before fit',sha(file),{k:v['tolerance'] for k,v in info['limits'].items()})
    report['precision'] = sha(file)
    report['controller'] = sha(ROOT/'pipeline/depth/optimize.py')
    report['start'] = score(v,t,captures.values(),info['limits'])
    assert not all_pass(report['start'],MAIN)
    for key,group in [('four',MAIN),('five',(*MAIN,'extra')),('mixed',tuple(captures))]:
        use = [captures[k] for k in group]
        p,steps = solve(v,t,use,maps,iterations=9)
        (out,tri),code = roundtrip('measured-body-'+key,1000*p,t)
        assert np.array_equal(tri,t) and code==previous['fits'][key]['export']
        out *= .001
        fixed = solve(target,t,use,maps,iterations=1)[0]
        copy = np.max(np.abs(fixed-target))
        assert not copy
        diff = np.sum(axes[ids]*(out[ids]-v[ids]),axis=1)
        result = score(out,tri,captures.values(),info['limits'])
        report['fits'][key] = dict(export=code,unchanged=copy,recovered=diff[-2:],rays=result)
        print(key,'fixed point',copy,'recovered (m)',diff[-2:],'SHA',code)
        for k,r in result.items():
            d = r['depth']
            print(k,d['agreeing'],'of',d['valid'],'max',d['worstObserved'],'tolerance',d['tolerance'])
    save(DEST/'body-measured.json',report)
    for key,want in [('four',MAIN),('five',(*MAIN,'extra')),('mixed',tuple(captures))]:
        rows = report['fits'][key]['rays']
        assert all_pass(rows,want)
        assert all(not rows[k]['passed'] for k in captures if k not in want)


if __name__=='__main__':
    run()
