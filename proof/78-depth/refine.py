"""Paired, secondary experiment on differential errors and coverage preservation.

The original study, its grades and its GLBs are immutable. Use the same
source cameras and the same three scales, starting from the checked mesh.
"""
from dataclasses import asdict,dataclass
import argparse
import time
from scipy import sparse
from common import HERE,ROOT,CACHE,read,sha,save,np
from experiment import FREEZE,verify
from data import paths
from fields import native
from compare import check_export
from trace import surface,profile
from base import triangles,catmull
from conform import neighbor
from clay import registration,depth_fit,rig,strain,margins,score
from clay.fit import safety,validate_motion
from clay.verify import Rig,rig_checks
from clay.project import outline
from depth import fusion,bands
from depth.rays import face_geometry
from turnaround.workflow import compare
from turnaround.fields import measurement
from sculpt import finish,sockets


@dataclass(frozen=True)
class Policy:
    iterations: int = 5
    fraction: float = .99
    strain: float = .38
    grazing: float = .18


def support(mid,first,stencil,vertices,faces,panels,axes,width):
    """Taper updates close to silhouette extrema of the main cameras."""
    boundary = np.zeros(len(vertices),bool)
    for k,o in panels.items():
        if k not in (*registration.MAIN,'atlasFront'):
            continue
        xy,_,triples,_,_ = outline(o,vertices,faces)
        x,y = xy.T
        close = o.sdf[y,x]>=-width*o.cam.scale
        boundary[triples[close].ravel()] = True
    block = (stencil.T@boundary.astype(float)>0.).astype(float)
    smooth = neighbor(len(mid),first)
    for _ in range(10):
        block = np.maximum(.95*(smooth@block),block)
    return axes*(1.-block[:,None])


def correction(body,vertex,skin,eyes,faces,panels,views,span,limits,policy):
    ids,q,_ = rig.patches(body)
    S,first = catmull(len(ids),q)
    U,last = catmull(S.shape[0],first)
    mid = S@body[ids]
    assert np.array_equal(triangles(last),skin)
    tri = triangles(first)
    G,mass = strain.operator(mid,tri)
    _,area = face_geometry(mid,tri)
    L = G.T@sparse.diags(area.repeat(2))@G
    rule = depth_fit.Recipe()
    bend = rule.bending*span
    stiffness = (span*rule.stiffness)**2*L+sparse.diags(rule.screen*mass)
    stiffness += bend**4*L.T@sparse.diags(1./mass)@L
    axes = depth_fit.direction(mid,first,S@depth_fit.anchors(body)[ids],span)
    axes = support(mid,first,U,vertex,faces,panels,axes,bend)
    fixed = np.linalg.norm(axes,axis=1)<1.e-10
    maps = fusion.basis(axes,U)
    prior = sum(sparse.diags(a)@stiffness@sparse.diags(a) for a in axes.T)
    settings = fusion.Settings(slopes=rule.slopes*span)
    start = mid.copy()
    v = vertex
    record = []
    tolerance = limits['depth']['toleranceSpan']*span
    scales = [(r,tol) for k,r,tol in score.band_spec(limits,span)]
    for i in range(policy.iterations):
        pull = -np.sum(axes*(stiffness@(mid-start)),axis=1)
        equations = bands.equations(v,faces,views,tolerance,scales,occluder=eyes,grazing=policy.grazing)
        step,_ = fusion.increment(v,faces,equations,maps,settings,prior=prior,pull=pull,occluder=eyes)
        delta,guard = strain.limit(mid,tri,axes*step[:,None]*policy.fraction,fixed,policy.strain)
        maximum = float(np.linalg.norm(delta,axis=1).max())
        trial = v+U@delta
        ok = safety(v,trial,skin)
        if not ok['ok']:
            trial,contact = margins.backtrack(v,trial,sparse.eye(len(v),format='csr'),faces,
                                              neighbor(len(v),skin),expand=True)
        else:
            contact = None
        v,gains = depth_fit.guarded(v,skin,trial-v)
        mid += delta*gains[-1]['gain']
        record.append(dict(iteration=i,guard=guard,initial=ok,contact=contact,final=gains,peak=maximum))
        print('Step',i+1,maximum,'mm',gains[-1]['gain'],flush=True)
    return v,record


def design():
    return dict(study=sha(FREEZE),inserts=sha(HERE/'inserts.json'),policy=asdict(Policy()),
                operator=sha(ROOT/'pipeline/depth/bands.py'),driver=sha(HERE/'refine.py'),
                limits=sha(HERE/'tolerances.json'))


def run(name,kind,method):
    t0 = time.monotonic()
    folder,_,_,cal = paths(name,kind)
    before = check_export(name,method+'-checked')
    prior,span,p,body,joints,parts,eyes = finish.inputs(before,cal)
    pose = Rig(before)
    finish.check_parts(pose,[*parts,rig.eyeballs(eyes,joints)])
    v,t = pose.parts['Skin']
    source,_,_,panels,reg = registration.load(folder,cal)
    dataset = native(name,kind)
    raw = read(dataset/'registration.json')
    assert prior['native']==sha(dataset/'registration.json')
    fixture = score.Fixture.load(cal,reg)
    count = 4 if method in ('four','directFour') else 10
    views = depth_fit.observations(source,panels,reg,count,depth_fit.Recipe(),None,dataset)
    limits = read(HERE/'tolerances.json')['limits']
    destination = CACHE/name/'bands'/method
    destination.mkdir(parents=True,exist_ok=True)
    out = HERE/name/'bands'
    print('Fit',name,kind,method,sha(before),flush=True)
    proposal,steps = correction(body,v,t,pose.parts['Eyes'],fixture.cut,panels,views,span,limits,Policy())
    def images():
        for view in views:
            yield measurement(dataset,view.name,raw)
    adjusted,lock = bands.keep_hits(v,finish.storage(proposal),fixture.cut,images)
    assert 'rejected' not in lock[-1]
    print('Support',lock,flush=True)
    assert np.array_equal(finish.storage(adjusted),adjusted)
    state = dict(parent=sha(before),design=design(),rigParent=prior['sha256'],published=False,
                 policy=asdict(Policy()),steps=steps,locks=lock,safety=safety(v,adjusted,t))
    assert state['safety']['ok']
    parts[0].v = adjusted
    parts.append(rig.eyeballs(eyes,joints))
    file = destination/'clay.glb'
    rig.export(file,joints,parts)
    back = Rig(file)
    finish.check_parts(back,parts)
    assert np.array_equal(back.parts['Skin'][0],adjusted)
    assert pose.names==back.names and all(np.array_equal(w,pose.weights[k][j])
        for k,weights in back.weights.items() for j,w in weights.items())
    state['rig'] = rig_checks(file,True)
    validate_motion(state['rig'])
    state['sockets'] = sockets.verify(back,body,eyes,p,span)
    assert all(o['n']>0 and not o['satellitePx'] for o in state['sockets']['optical'])
    state.update(section=surface(*back.parts['Skin']),glb=sha(file),elapsed=time.monotonic()-t0)
    print('Verified',sha(file),profile(state['section']),flush=True)
    save(out/(method+'.json'),state)
    result = compare(file,reg,cal,raw,dataset,limits)
    assert result['glb']==sha(file)
    old = read(HERE/name/'scores'/kind/(method+'-checked.json'))
    assert all(result[k]==old[k] for k in ('limits','calibration','evidence'))
    save(out/(method+'-scores.json'),result)
    for key,r in result['views'].items():
        prev = old['views'][key]
        assert prev['depth']['valid']==r['depth']['valid']
        if key in {o.name for o in views}:
            assert r['depth']['covered']>=prev['depth']['covered']
        print('Change',key,'Δ hits',r['depth']['covered']-prev['depth']['covered'],
              'percentage points',*[round((r[k]['within']-prev[k]['within'])*100,5)
                                    for k in ('depth','local','fine')],flush=True)


if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('tasks',nargs='+',help='person/method')
    verify()
    for task in args.parse_args().tasks:
        name,method = task.split('/')
        if method not in ('ten','four','direct','directFour'):
            raise ValueError('Expected fixed main or full fit')
        run(name,'direct' if method.startswith('direct') else 'saved',method)
