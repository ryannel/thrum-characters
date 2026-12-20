"""One broad correction for exterior excess corroborated by opposite cameras.

Reuse the exact earlier head basis, coverage repair and export checks. No
landmark, anatomical patch or individual profile row enters the outline term.
"""
import argparse
from datetime import datetime,timezone
from time import monotonic
from unittest.mock import patch
from scipy import sparse
from common import HERE,ROOT,CACHE,read,sha,np,save
from depth import silhouette,retention,envelope,relative,fusion
from depth.rays import face_geometry,digest
from clay import score,depth_fit
from clay.bundle import weights
from clay.verify import Rig
from base import ramp
from revisions import balance
from render import Source
from compare import check_export
from chord_fit import coverage
from paired_balance import certify,METHODS
from profile_report import evaluate_close
from profiles import compare as outlines
from trace import surface,profile
from turnaround.workflow import compare
from turnaround.fields import measurement
import reserve_fit

SEAL = HERE/'hull-design.json'


def verify(seal=False):
    reserve_fit.verify()
    files = [ROOT/'pipeline/depth/silhouette.py',HERE/'correlation.py',HERE/'hull_fit.py']
    r = read(HERE/'correlation.json')
    assert r['tolerances']==sha(HERE/'tolerances.json')
    settings = dict(prior=sha(reserve_fit.SEAL),repeat=sha(HERE/'correlation.json'),
                code={str(p.relative_to(ROOT)):sha(p) for p in files},lengthSpan=r['lengthMm']/r['span'],
                scope='Orla saved trials. Transfer to three previously studied sets. No new holdout.',
                experiment='One coupled broad update from the coverage correction. Require opposite masks.')
    if seal and not SEAL.exists():
        save(SEAL,dict(utc=datetime.now(timezone.utc).isoformat(),design=settings))
    if settings!=read(SEAL)['design']:
        raise ValueError('Different paired outlines or correlation length')
    return settings


def path(name,kind):
    return CACHE/name/'hull'/METHODS[kind]/'clay.glb'


def masks(source):
    out = {}
    for key in source.main:
        fixed = source.domain(key)[0]
        if digest(fixed)!=source.raw['views'][key]['source']:
            raise ValueError('Different native silhouette')
        out[key] = silhouette.Outline(source.camera(key),fixed)
    return out


def proposal(fields,length,body,vertex,skin,eyes,faces,panels,views,span,limits):
    policy = depth_fit.Recipe()
    base,tri,active,maps,stencil,_ = balance.basis(body,skin,span,policy)
    if not set(fields)<=set(o.name for o in views):
        raise ValueError('Exterior constraints outside available cameras')
    width = limits['depth']['toleranceSpan']*span
    bands = tuple((r,tol) for _,r,tol in score.band_spec(limits,span))
    pr = relative.Precision(width,bands,slopes=policy.slopes*span)
    normal,area = face_geometry(vertex,faces)
    mass = np.bincount(faces.ravel(),np.repeat(area/3.,3),minlength=len(vertex))
    confidence = {k:weights(vertex,panels[k].confidence,span)*ramp(-2.17,-1.65,vertex[:,1]/span)
                  for k in fields}
    L,_ = retention.operator(base,tri,length)
    prior = sparse.block_diag([L[active][:,active]]*3,format='csc')
    stats = {}

    def constraints():
        yield from silhouette.rows(fields,vertex,maps,mass,confidence,width,width/1.96,stats)
        planes = fusion.plane_rows(maps,faces,normal)
        for o in views:
            yield from retention.reserve(o,vertex,vertex,faces,planes,normal,pr,occluder=eyes)

    x,log = relative.increment(vertex,faces,views,maps,pr,prior=prior,
                               constraints=constraints(),occluder=eyes)
    delta = stencil[:,active]@x.reshape(3,-1).T
    return vertex+delta,[dict(system=log,length=length,exterior=stats,
                            peak=float(np.linalg.norm(delta,axis=1).max()))]


def fit(source,parent,target):
    from functools import partial
    signatures = verify()
    span = source.fixture.span
    fields = masks(source)
    lim = read(HERE/'tolerances.json')['limits']
    length = signatures['lengthSpan']*span
    radius = max(r for _,r,_ in score.band_spec(lim,span))

    def restore(v,trial,t,stream,reach,*,store):
        return retention.retain(v,trial,t,stream,radius,store=store)

    with patch.object(balance,'proposal',partial(proposal,fields,length)), \
         patch.object(envelope,'retain',restore):
        info = balance.fit(source.path,source.cal,source.native,parent,target,lim)
    assert info['parent']==sha(parent) and info['sha256']==sha(target)
    assert info['after']['clear'] and info['safety']['ok'] and not info['published']
    for row in info['trials']:
        row['reach'] = radius
    save(target.with_name('report.json'),info)
    print('Outline terms',info['steps'][0]['exterior'],'gain',info['trials'][-1]['gain'],flush=True)
    return info


def run(name,kind):
    t0 = monotonic()
    policy = verify()
    src = Source(name,kind)
    label = METHODS[kind]+'-checked'
    original = check_export(name,label)
    parent = reserve_fit.path(name,kind)
    baseline = read(HERE/name/'reserve'/(kind+'.json'))
    assert sha(original)==baseline['parent'] and sha(parent)==baseline['glb']
    print(name,kind,'from',sha(parent),flush=True)
    file = path(name,kind)
    checked = fit(src,parent,file)
    sweep = certify(file)
    assert sweep['passed'] and sweep['glb']==sha(file)
    section = surface(*Rig(file).parts['Skin'])
    print('Export',sha(file),'widths',profile(section),flush=True)
    result = compare(file,src.reg,src.cal,src.raw,src.native,checked['limits'])
    record = coverage(src,label,file,result)
    assert not any(c['lost'] for c in record.values())
    base = src.reports[label]
    assert all(base[k]==result[k] for k in ('limits','calibration','evidence'))
    # Check both links in the chain, including hits made by the intermediate pass.
    meshes = [src.fixture.geometry(p)[0] for p in (parent,file)]
    extra = {}
    for k in src.views:
        o = measurement(src.native,k,src.raw)
        previous,latest = [o.valid&(o.render(*g)[0]>=0) for g in meshes]
        lost,new = int((previous&~latest).sum()),int((latest&~previous).sum())
        assert not lost and new+baseline['coverage'][k]['gained']==record[k]['gained']
        extra[k] = dict(lost=lost,gained=new)
        print('Change',k,*[round(100*(result['views'][k][b]['within']-base['views'][k][b]['within']),4)
                            for b in ('depth','local','fine')],'new hits',new,flush=True)
    if kind=='direct':
        evaluate_close(name,file,folder='hull')
    doc = dict(published=False,design=policy,glb=sha(file),role='hull',source=kind,checked=checked,
               parent=sha(original),intermediate=sha(parent),section=section,sweep=sweep,
               coverage=record,additional=extra)
    folder = HERE/name/'hull'
    save(folder/(kind+'-outlines.json'),outlines(src,{'hull':file}))
    save(folder/(kind+'-scores.json'),result)
    save(folder/(kind+'.json'),doc)
    print('Verified',name,kind,'after',round(monotonic()-t0,2),'seconds',flush=True)


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--seal',action='store_true')
    args.add_argument('tasks',nargs='*')
    opts = args.parse_args()
    verify(opts.seal)
    for job in opts.tasks:
        run(*job.split('/'))
