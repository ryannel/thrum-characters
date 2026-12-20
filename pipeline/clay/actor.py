"""Transfer a solved HM08 cage to Thrum's compact performance pipeline.

The inputs live in a private work directory. No Studio registration, cached
identity, scan, scalp, rendered hair, or published cast assets are consulted.
"""
import json
import shutil
import numpy as np
from PIL import Image

from base import human, resolve_recipe, skeleton
from banana import sha
from conform import Fit, camera, landmarks
from .observations import checked


def stage(source, work):
    dest=work/'sources'/source.name
    files={'recipe.json','concept.png','mouth-study-input.png'}
    parents=dict(front='concept', stroma='concept', mask='front', normal='front',
                 depth='front', closed='front', stretch='front', compress='front')
    parents.update({'stretch-normal':'stretch','compress-normal':'compress',
                    'mouth-study':'mouth-study-input','mouth-mask':'mouth-study'})
    for k,parent in parents.items():
        checked(source/(k+'.png'),source/(parent+'.png'))
        files.update([k+'.png',k+'.json'])
    for k in ('concept','front','closed','stretch','compress'):
        p=source/(k+'.points.json')
        data=json.loads(p.read_text())
        if data['sha256']!=sha(source/(k+'.png')) or len(data['points'])!=478:
            raise ValueError('Stale performance landmarks '+k)
        files.add(p.name)
    # The dental macro has no independent pose. Recreate its parent crop.
    p=landmarks(source,'stretch')
    mid=(p[13]+p[14])*.5
    w=np.linalg.norm(p[468]-p[473])*.74
    with Image.open(source/'stretch.png') as frame, Image.open(source/'mouth-study-input.png') as supplied:
        crop=frame.crop((*list(mid-[w,w*.5625]),*list(mid+[w,w*.5625])))
        if not np.array_equal(np.asarray(crop),np.asarray(supplied)):
            raise ValueError('Unregistered dental input')
    dest.mkdir(parents=True,exist_ok=True)
    unexpected={p.name for p in dest.iterdir()}-files-{'maps'}
    if unexpected:
        raise ValueError('Unexpected conditioning sources '+str(unexpected))
    for key in sorted(files):
        shutil.copyfile(source/key,dest/key)
    (dest/'maps').mkdir(exist_ok=True)
    (work/'references.json').write_text(json.dumps({k:sha(dest/k) for k in sorted(files)},indent=2)+'\n')
    return dest


def optical_centres(eyes,span):
    """Keep the observed separation when replacing lid supports with globes.

    The centre of the gap between the canthi is a good place for a wide
    blank support. It is not the optical axis. Keep the shared horizontal
    gaze in the existing animation model. Reject an axis outside the lid
    support, so mislabeled captures cannot wrench the two orbits apart.
    """
    corrected=[]
    for c,r,i in eyes:
        target=np.copysign(span*.005,c[0])
        if not np.isfinite(target) or abs(c[0]-target)>r[0]/3:
            raise ValueError('Inconsistent aperture and pupil span')
        corrected.append((np.r_[target,c[1:]],r,i))
    return corrected


def from_cage(d, sculpt, cache):
    from .fit import validate_motion
    report=json.loads((sculpt/'report.json').read_text())
    if (sha(sculpt/'cage.npz')!=report['cage'] or sha(sculpt/'clay.glb')!=report['sha256']
            or report['inputs']['front']!=sha(d/'front.png') or report['inputs']['recipe']!=sha(d/'recipe.json')
            or 'additionalFit' not in report or 'ablation' in report):
        raise ValueError('Expected this portrait’s ten-view fit')
    validate_motion(report['rig'])
    cache.mkdir(parents=True,exist_ok=True)
    from turnaround import scaled_recipe
    cfg=resolve_recipe(scaled_recipe(json.loads((d/'recipe.json').read_text())))
    if report.get("spanMm",cfg["pupilSpanMm"]) != cfg["pupilSpanMm"]:
        raise ValueError("Motion and surface pupil spans disagree")
    source=human(cfg)
    origin=np.r_[0.,source[[6785,6828],1:].mean(0)]
    pts=landmarks(d)
    from .frame import leveled,basis
    roll=report.get('reference',{}).get('frames',{}).get('reference',{}).get('rollDeg',0.)
    center,px=camera(leveled(pts,roll),.01*cfg['pupilSpanMm'])
    eyes=[]
    with np.load(sculpt/'cage.npz') as data:
        v=data['body']*.01+origin
        # The clay uses insert ellipsoids. A rotating eye must be spherical.
        # Keep the fitted apex fixed when fitting the performance radius.
        for c,r,i in zip(data['centres'][::-1],data['radii'][::-1],data['rings'][::-1],strict=True):
            eyes.append((origin+.01*c,np.full(3,r[2]*.01),i))
    if v.shape!=source.shape or not np.isfinite(v).all() or len(eyes)!=2:
        raise ValueError('Invalid motion cage')
    if report.get('reference'):
        for key in ('front','landmarks','recipe'):
            if report['reference']['inputs'][key]!=report['inputs'][key]:
                raise ValueError('Reference belongs to another portrait')
        eyes=optical_centres(eyes,cfg['pupilSpanMm'])
    fit=Fit(d,cfg,v,source,pts,center,px,origin[1],origin[2],eyes,center,px,0.,cache)
    if roll:
        fit.portrait_rotation=basis(roll)
    fit.camera_cage=v.copy()
    fit.mouth_offset,fit.registration=oral_registration(fit)
    return fit,report


def consensus_translation(deltas):
    """Translate only a common shift predictable from the other sites.

    Both lip corners and the midpoint of the wet line are independent
    witnesses. A wider mouth or a single bad landmark must not move all
    the facial animation. Shrink by the variance of the pooled estimate.
    """
    d=np.asarray(deltas,float)
    if d.shape!=(3,2) or not np.isfinite(d).all():
        raise ValueError('Expected three pairs of labial measurements')
    mean=d.mean(0)
    free=np.linalg.norm(d,axis=1)
    cross=np.linalg.norm(d-(d.sum(0)-d)/2,axis=1)
    noise=np.var(d,axis=0,ddof=1).sum()/len(d)
    gain=0. if np.any(cross>=free) else max(0.,1.-noise/max(1.e-12,float(mean@mean)))
    return mean*gain,dict(offsets=d,unregisteredMm=free,leaveOneOutMm=cross,gain=gain)


def oral_registration(fit):
    from conform import mirror
    p=(fit.pts-fit.center)*[100./fit.scale,-100./fit.scale]
    if getattr(fit,'portrait_rotation',None) is not None:
        p=p@fit.portrait_rotation
    neutral=(fit.v[:,:2]-[0,fit.eye_y])*100.
    pairs=([mirror()[7191]],[7191],[474,493])
    sites=([61],[291],[13,14])
    shift,info=consensus_translation([neutral[a].mean(0)-p[b].mean(0)
                                      for a,b in zip(pairs,sites)])
    if np.linalg.norm(shift)>.15*fit.cfg['pupilSpanMm']:
        raise ValueError('Unregistered expression photos')
    info['translationMm']=shift
    return (shift if np.any(shift) else None),info


def calibrate(fit,report):
    from character_fit import clean, dimensions, neutral, configure_bite, calibrate_hinge, value
    from compact_fit import register_incisors
    from observations import load
    from articulation import vestibule
    fit.studies=load(fit,mouth_offset=fit.mouth_offset)
    # The original front, including its own maps, measures the expression
    # deltas. The new atlas owns neutral geometry and base colour.
    registration=dict(method='ten-view', initial={},final={}, neutralSha256=report['sha256'],
                      mouth=fit.registration)
    spec=fit.identity=dimensions(fit,fit.studies,registration,{},compact=True)
    for fields in spec['regions'].values():
        for measurement in fields.values():
            # The legacy field descriptions enumerate the full capture
            # protocol. Do not claim scans or expressions that are absent.
            def evidence(x):
                if x=='target.glb' or x.startswith('scan/'):
                    return 'ten-view'
                if x.startswith('performance/'):
                    key=x.split('/')[1]
                    return key if (fit.d/(key+'.png')).exists() else 'compact estimate'
                return x
            measurement['sources']=list(dict.fromkeys(map(evidence,measurement['sources'])))
    neutral(fit)
    spec['oralOriginMm']=((fit.v[474]-[0,fit.eye_y,fit.eye_z])*100).round(7).tolist()
    register_incisors(spec)
    configure_bite(fit)
    calibrate_hinge(fit)
    fit.camera_cage=fit.v.copy()
    lip,weight,delta=vestibule(fit)
    fit.v[lip]+=.01*delta
    fit.camera_cage[lip]+=.01*delta
    for i,(center,rad,lid) in enumerate(fit.eyes):
        radius=value(fit,'eyes.radius')[1-i]*.01
        fit.eyes[i]=(center+[0,0,rad[0]-radius],np.full(3,radius),lid)
    configure_bite(fit)
    (fit.cache/'motion.json').write_text(json.dumps(clean(spec),indent=2,allow_nan=False)+'\n')


def animate(fit):
    from anatomy import face_shapes, head_mesh, neck_mesh
    shapes=face_shapes(fit)
    joints,w=skeleton(fit.v)
    for center,_,_ in fit.eyes:
        name='Eye'+('Left' if center[0]>0 else 'Right')
        joints[name]=(center,center+[0,0,.1],'Head')
    w=np.pad(w,((0,0),(0,len(joints)-w.shape[1])))
    head=head_mesh(fit,shapes,joints)
    neck=neck_mesh(fit,joints,w,0)
    return shapes,joints,head,neck
