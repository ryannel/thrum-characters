"""Intersect the support categories on identical quadrature samples.

The photographs never identify skin through a beard. The support shown here
is support for the visible outer surface, evaluated at the old GLB.
"""
import cv2
import sys
from common import HERE, BASE, read, save, sha, np
from data import paths
from clay import registration
from clay.observations import DENSE
from clay.verify import Rig
from depth.rays import face_geometry,digest
from turnaround.sampling import areas,visible
from raster import sample


def reach(name,cohort):
    folder,_,_,cal = paths(name,cohort)
    _,_,_,panels,report = registration.load(folder,cal)
    archive = read(HERE/name/(cohort+'-support.json'))
    file = BASE/name/'clay.glb'
    if (archive['surface']!=sha(file) or archive['archive']!=sha(cal/'support.npz') or
            archive['cameras']!=sha(cal/'cameras.json')):
        raise ValueError('Different geometry or range support')
    v,t = Rig(file).parts['Skin']
    span = report['span']
    t = registration.head_triangles(v,t,span)
    n,area = face_geometry(v,t)
    area,regions = areas(v,t,span)
    points = ((v[t]+v[t].mean(1)[:,None,:])*.5).reshape(-1,3)
    weights = area.repeat(3)/3.
    regions['headAndNeck'] = np.ones(len(t),bool)
    ring = {k:panels['atlasFront'] if k=='front' and 'atlasFront' in panels else panels[k] for k in DENSE}
    visibility = visible(v,t,n,ring)
    rows = []
    with np.load(cal/'support.npz',allow_pickle=False) as rec:
        for key,o in ring.items():
            label = 'atlasFront' if key=='front' and 'atlasFront' in panels else key
            if digest(rec[label])!=archive['views'][label]['classification']:
                raise ValueError('Different evidence map')
            xy = registration.rigid(o.cam).project(points)[:,:2]
            code = sample(rec[label],xy,cv2.INTER_NEAREST)
            rows.append(np.where(visibility[key][1],code,0))
    code = np.stack(rows)
    observed = code>0
    # DENSE follows the orbit, so the first four cells include two obliques.
    main = observed[[DENSE.index(k) for k in registration.MAIN]].any(0)
    ring = observed[:8].any(0)
    all_views = observed.any(0)
    oblique = ring&~main
    poles = all_views&~ring
    agreed = (code==2).any(0)
    conflict = (code>2).any(0)
    multiview = observed.sum(0)>1
    weak = all_views&~agreed&~conflict
    disputed = all_views&~agreed&conflict
    certain = agreed&~conflict
    mixed = agreed&conflict
    missed = ~all_views
    # Lower numbers take precedence in the visualization. Keep both
    # absolute counts and the denominator of every intersection.
    evidence = dict(consistent=certain,partial=mixed,unconfirmed=weak,contradicted=disputed,blind=missed)
    assert np.all(sum(x.astype(int) for x in evidence.values())==1)
    groups = dict(main=main,oblique=oblique,pole=poles,unseen=missed)
    label = np.argmax(np.stack(list(evidence.values())),axis=0)
    gain = np.argmax(np.stack(list(groups.values())),axis=0)
    result = dict(glb=sha(file),source=sha(HERE/name/(cohort+'-support.json')),samples=digest(points),
                  jawConfidence=report['jawConfidence'],regions={})
    for key,roi in regions.items():
        w = weights*roi.repeat(3)
        mass = lambda cond:float(w[cond].sum())
        def measure(test):
            return dict(totalMm2=mass(test),anyAgreement=mass(test&agreed),multiple=mass(test&multiview),
                        byClass={k:mass(test&mask) for k,mask in evidence.items()})
        item = measure(np.ones(len(points),bool))
        item['firstSupported'] = {k:measure(mask) for k,mask in groups.items()}
        result['regions'][key] = item
        if key!='headAndNeck':
            for group,field in [('main','mainMm2'),('oblique','obliqueGainMm2'),
                                ('pole','poleGainMm2'),('unseen','blindMm2')]:
                if not np.allclose(mass(groups[group]),archive['visible'][key][field]):
                    raise ValueError(f'Inconsistent support for {key} {group}')
            for where,goal in [('visible',all_views),('corroborated',agreed)]:
                if not np.allclose(mass(goal),archive[where][key]['supportedMm2']):
                    raise ValueError('Sample census failed')
        if key in ('crown','underside','headAndNeck'):
            final = item['firstSupported']['pole']
            print(name,cohort,key,'gain, also confirmed, blind',*[round(x,2) for x in
                  (final['totalMm2'],final['anyAgreement'],item['byClass']['blind'])],flush=True)
    save(HERE/name/(cohort+'-reach.json'),result)
    return (v,t,n),gain,label


if __name__=='__main__':
    for job in sys.argv[1:]:
        reach(*job.split('/'))
