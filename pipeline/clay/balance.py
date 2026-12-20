"""Additional coupled depth and relief fit on a checked HM08 export.

Leave the registered images, original cage and rig in place. A smooth vector
field through both levels of subdivision can move a patch without flattening
an unsupported peak onto an outline. Re-test coverage after float storage.
"""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy import sparse
from banana import sha
from base import triangles,catmull,ramp
from conform import neighbor
from depth import chords,envelope,relative,steps
from depth.rays import face_geometry
from sculpt import finish,sockets
from turnaround.fields import measurement
from . import registration,depth_fit,rig,strain,margins,score
from .fit import safety,validate_motion
from .verify import Rig,rig_checks
from .bundle import weights


def basis(body,skin,span,recipe):
    ids,quad,_ = rig.patches(body)
    base = body[ids]
    S,first = catmull(len(ids),quad)
    U,last = catmull(S.shape[0],first)
    if not np.array_equal(triangles(last),skin):
        raise ValueError('Different subdivision topology')
    # The same contour can be tangent in one camera and frontal in
    # another. Allow all three components, preserving attachment points.
    active = (base[:,1]>-2.18*span)&(depth_fit.anchors(body)[ids]==0.)
    tri = triangles(quad)
    G,mass = strain.operator(base,tri)
    _,area = face_geometry(base,tri)
    L = G.T@sparse.diags(area.repeat(2))@G
    stiffness = (span*recipe.stiffness)**2*L+sparse.diags(recipe.fine_screen*mass)
    stiffness += (span*recipe.bending)**4*L.T@sparse.diags(1./mass)@L
    K = stiffness[active][:,active]
    prior = sparse.block_diag([K]*3,format='csc')
    stencil = (U@S).tocsr()
    matrix = stencil[:,active]
    null = sparse.csr_matrix(matrix.shape)
    maps = tuple(sparse.hstack([matrix if i==j else null for j in range(3)],format='csr')
                 for i in range(3))
    return base,tri,active,maps,stencil,prior


def weighted(views,precision,support):
    """Scale range influence only, preserving the tangent energy exactly.

    All cameras share a slope length. A common amplitude keeps the confidence
    fields in [0,1] and allows a single inverse square-root slope adjustment.
    """
    factors = {o.name:support.factor(o) for o in views}
    scale = max(float(a.max()) for a in factors.values())
    if not np.isfinite(scale) or scale<=0.:
        raise ValueError('Bad range support')
    result = []
    for o in views:
        v = (factors[o.name]/scale)**2
        if o.range_confidence is not None:
            v *= o.range_confidence
        result.append(replace(o,weight=o.weight*scale,range_confidence=v))
    return result,replace(precision,slopes=precision.slopes/np.sqrt(scale))


def proposal(body,vertex,skin,eyes,faces,panels,views,span,limits,support=None,*,directional=False):
    policy = depth_fit.Recipe()
    base,tri,active,maps,stencil,prior = basis(body,skin,span,policy)
    width = limits['depth']['toleranceSpan']*span
    bands = tuple((r,tol) for _,r,tol in score.band_spec(limits,span))
    precision = relative.Precision(width,bands,slopes=policy.slopes*span)
    _,area = face_geometry(vertex,faces)
    lump = np.bincount(faces.ravel(),np.repeat(area/3.,3),minlength=len(vertex))
    primary = {o.name:o for o in views if o.name in (*registration.MAIN,'atlasFront')}
    # Native vote odds apply to range terms only. Keep the original weight
    # of each camera for the separate depth and normal comparison.
    observed = views
    if support is not None:
        views,precision = weighted(views,precision,support)
        edge_views = {o.name:o for o in views if o.name in primary}
    field = {k:weights(vertex,panels[k].confidence,span)*ramp(-2.17,-1.65,vertex[:,1]/span)
             for k in primary}

    def constraints(v,terms):
        for k,view in primary.items():
            yield from envelope.rows(view,v,faces,maps,lump,field[k],
                                     reach=len(bands)*span,width=policy.rejection*span)
            if support is not None:
                yield from steps.rows(edge_views[k],v,faces,maps,tolerance=width,
                                      reach=max(r for r,_ in bands),occluder=eyes,
                                      channel_weight=len(bands))
        if directional:
            yield from chords.constraints(v,faces,observed,maps,precision,original=vertex,
                                          occluder=eyes,stats=terms)

    v = vertex
    cage = base.copy()
    record = []
    for _ in range(policy.anchor_iterations):
        pull = -(prior@(cage[active]-base[active]).T.ravel())
        terms = {}
        step,stats = relative.increment(v,faces,views,maps,precision,prior=prior,pull=pull,
                                       constraints=constraints(v,terms),occluder=eyes)
        if directional:
            stats['directional'] = terms
        trial = np.zeros_like(base)
        trial[active] = step.reshape(3,-1).T*policy.step
        delta,guard = strain.limit(cage,tri,trial,~active,bound=.38)
        peak = float(np.linalg.norm(delta,axis=1).max())
        target = v+stencil@delta
        ok = safety(v,target,skin)
        contact = None
        if not ok['ok']:
            target,contact = margins.backtrack(v,target,sparse.eye(len(v),format='csr'),
                                               faces,neighbor(len(v),skin),expand=True)
        v,gains = depth_fit.guarded(v,skin,target-v)
        cage += delta*gains[-1]['gain']
        record.append(dict(system=stats,guard=guard,initial=ok,contact=contact,final=gains,peak=peak))
    return v,record


def fit(folder,calibration,native,source,target,limits,*,count=10,support=None,directional=False,joint=False):
    """Write a separate candidate after retaining native hits and checking eyes."""
    if joint and (directional or support is not None):
        raise ValueError('Run the joint fit separately from the other comparisons')
    source,target = Path(source),Path(target)
    if source.resolve().parent==target.resolve().parent:
        raise ValueError('Keep the original export')
    raw,p,points,panels,reg = registration.load(folder,calibration)
    root = json.loads((native/'registration.json').read_text())
    parent,span,landmarks,body,joints,parts,eyes = finish.inputs(source,calibration)
    if (parent['native']!=sha(native/'registration.json') or not np.array_equal(landmarks,p)
            or root['calibration']!=parent['calibration'] or not parent.get('after',{}).get('clear')):
        raise ValueError('Different evidence or unchecked eye insert')
    original = Rig(source)
    finish.check_parts(original,[*parts,rig.eyeballs(eyes,joints)])
    fixture = score.Fixture.load(calibration,reg)
    views = depth_fit.observations(raw,panels,reg,count,depth_fit.Recipe(),None,native)
    vertex,skin = original.parts['Skin']
    if support is not None:
        support.verify(root,native,limits,span,count)
    if joint:
        from . import continuation
        from depth import retention
        proposal_v,record = continuation.fit(body,vertex,skin,fixture.cut,views,span,limits,
                                              occluder=original.parts['Eyes'],joint_descent=True)
        log = [record]
        retain = retention.retain
    else:
        proposal_v,log = proposal(body,vertex,skin,original.parts['Eyes'],fixture.cut,panels,views,span,limits,
                                  support,directional=directional)
        retain = envelope.retain

    def inputs():
        for view in views:
            yield measurement(native,view.name,root)

    radius = max(r for _,r,tol in score.band_spec(limits,span))
    peak = float(np.linalg.norm(proposal_v-vertex,axis=1).max())
    target.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        file = Path(temp)/target.name
        trials = []
        for gain in (1.,.5,.25):
            # Joint descent smooths corrections at the broad relief scale.
            # Other trials use a cubic taper with maximum derivative 1.5.
            reach = radius if joint else max(radius,1.5*gain*peak/.38)
            trial = dict(gain=gain,reach=reach)
            trials.append(trial)
            v,history = retain(vertex,vertex+gain*(proposal_v-vertex),fixture.cut,
                               inputs,reach,store=finish.storage)
            trial.update(coverage=history,safety=safety(vertex,v,skin))
            if history[-1].get('rejected') or not trial['safety']['ok']:
                continue
            parts[0].v = v
            adjusted = sockets.seat(v,skin,sockets.outside(body,skin),eyes)
            adjusted = [a if a[0][2]<b[0][2] else b for a,b in zip(adjusted,eyes,strict=True)]
            all_parts = [*parts,rig.eyeballs(adjusted,joints)]
            rig.export(file,joints,all_parts)
            result = Rig(file)
            finish.check_parts(result,all_parts)
            if (not np.array_equal(result.parts['Skin'][0],v) or original.names!=result.names
                    or any(not np.array_equal(result.weights[k][j],w)
                           for k,r in original.weights.items() for j,w in r.items())):
                raise ValueError('Rig or skin changed in storage')
            checked = sockets.verify(result,body,adjusted,p,span,require=False)
            trial.update(eyesClear=checked['clear'],satellites=[o['satellitePx'] for o in checked['optical']])
            if not checked['clear'] or any(not o['n'] or o['satellitePx'] for o in checked['optical']):
                continue
            inspection = rig_checks(file,True)
            validate_motion(inspection)
            break
        else:
            raise ValueError('No safe update preserving coverage and aperture')
        with np.load(source.with_name('cage.npz'),allow_pickle=False) as archive:
            neutral = archive['subdivision']
        cage = file.with_name('cage.npz')
        np.savez(cage,body=body,centres=np.array([c for c,r,i in adjusted]),
                 radii=np.array([r for c,r,i in adjusted]),rings=np.array([i for c,r,i in adjusted]),
                 subdivision=neutral,offsets=v-neutral)
        info = dict(inputs=parent['inputs'],calibration=parent['calibration'],native=parent['native'],
                    cameraCount=count,used=[o.name for o in views],limits=limits,steps=log,trials=trials,
                    parent=parent['sha256'],parentCage=parent['cageHash'],published=False,
                    safety=trial['safety'],after=checked,rig=inspection,sha256=sha(file),cageHash=sha(cage),
                    translationMm=[float(a[0][2]-b[0][2]) for a,b in zip(adjusted,eyes,strict=True)])
        if support is not None:
            info['support'] = sha(support.folder/'index.json')
        if directional:
            info['directional'] = True
        if joint:
            info['joint'] = True
        report = file.with_name('report.json')
        report.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
        for part in (cage,file,report):
            part.replace(target.parent/part.name)
    return info

