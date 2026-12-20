"""Diagnose misplaced occlusion boundaries. The profiles are never used to fit."""
import sys
from scipy.spatial import cKDTree
from common import HERE,read,sha,np,save
from native_peers import policy,codes
from render import Source
from compare import score_file,check_export
from band_views import MODELS
from turnaround.fields import measurement
from clay import score


def trace(s,file,key,code,limit,geometry):
    """Does another visible pixel provide a nearby three-dimensional point?

    Compare discrete hit points within the same camera. This diagnostic can
    show a lateral error near an edge. It never gives credit for a neighbour.
    """
    view = measurement(s.native,key,s.raw)
    windows = score.windows(view,s.fixture,s.domain(key)[0])
    h,_,z = view.render(*geometry)
    pitch = view.camera.scale
    result = {}
    for region in ('earA','earB'):
        if windows[region] is None:
            continue
        _,box,mask = windows[region]
        good = np.zeros_like(code,bool)
        good[box] = mask
        selected = good & (code==1)
        missed = selected & (h<0)
        error = z-view.z
        y,x = np.where(selected & ~missed & (abs(error)>limit))
        tally = dict(supported=int(selected.sum()),missing=int(missed.sum()),
                     agreeing=int(selected.sum()-missed.sum()-len(x)),wrongHit=len(x),nearby=0)
        result[region] = tally
        if not len(x):
            continue
        # A point farther away than the margin in x or y cannot enter
        # the radius even when the depth error is exactly zero.
        radius = int(np.ceil(limit*pitch))
        roi = np.s_[max(0,y.min()-radius):y.max()+radius+1,max(0,x.min()-radius):x.max()+radius+1]
        yy,xx = np.where(h[roi]>=0)
        yy += roi[0].start
        xx += roi[1].start
        tree = cKDTree(np.c_[xx/pitch,yy/pitch,z[yy,xx]])
        d,j = tree.query(np.c_[x/pitch,y/pitch,view.z[y,x]],distance_upper_bound=limit)
        assert np.all(d[np.isfinite(d)]<limit)
        tally['nearby'] = count = int(np.isfinite(d).sum())
        if not count:
            continue
        i = int(np.argmax(abs(error[y,x])*np.isfinite(d)))
        u,v,w,b = int(x[i]),int(y[i]),int(xx[j[i]]),int(yy[j[i]])
        def sample(x0,y0):
            return dict(pixel=[x0,y0],depth=float(z[y0,x0]),face=int(h[y0,x0]),
                        source=float(view.z[y0,x0]) if view.valid[y0,x0] else None,peerClass=int(code[y0,x0]))
        ref = view.camera.unproject(np.array([u,v,view.z[v,u]]))
        alt = view.camera.unproject(np.array([w,b,z[b,w]]))
        assert np.isclose(np.linalg.norm(alt-ref),d[i])
        horizontal = np.arange(max(0,u-2*radius),min(z.shape[1],u+2*radius+1))
        tally['witness'] = dict(actual=sample(u,v),neighbour=sample(w,b),metricDistance=d[i],
            error=error[v,u],start=int(horizontal[0]),
            source=[float(view.z[v,k]) if view.valid[v,k] else None for k in horizontal],
            rendered=[float(z[v,k]) if h[v,k]>=0 else None for k in horizontal])
        print(s.name,s.target,file.parent.name,key,region,len(x),count,(u,v),
              round(float(error[v,u]),3),'nearby',round(d[i],3),flush=True)
    return dict(pitch=pitch,tolerance=limit,regions=result)


def run(name,kind):
    src = Source(name,kind)
    path = HERE/name/(kind+'-peers.json')
    options = read(path)
    assert options['settings']==policy(name,kind)
    label = MODELS[kind]+'-checked'
    file = check_export(name,label)
    ref = read(score_file(name,kind,label))
    data = read(HERE/name/(kind+'-peer-scores.json'))
    assert ref['glb']==sha(file)==data['candidates'][label] and data['peers']==sha(path)
    note = dict(glb=sha(file),peers=sha(path),views={})
    geo = src.fixture.geometry(file)[0]
    for key in dict.fromkeys((src.front,'front','left','right')):
        row = trace(src,file,key,codes(name,kind,key,options),ref['views'][key]['depth']['tolerance'],geo)
        summary = data['views'][key][label]['depth']['supportedRegions']
        for k,r in row['regions'].items():
            if r['supported']:
                assert all(r[j]==summary[k][j] for j in ('missing','agreeing'))
                assert r['supported']==summary[k]['valid']
        note['views'][key] = row
    save(HERE/name/(kind+'-edges.json'),note)


if __name__=='__main__':
    for job in sys.argv[1:]:
        run(*job.split('/'))
