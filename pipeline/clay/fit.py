"""Measure, solve and validate a neutral clay rig from the fitting set alone."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from swept import contacts
from . import curves, lips, metrics
from .anchors import frontal, coordinates, relax_margins
from .ear import fit_ears, align, ear_crops, field_error
from .observations import unpack
from .project import cameras
from .projection import refine
from .relief import integrate
from .rig import template, Surface, model, eyeballs, export
from .verify import rig_checks
from .volume import solve_volume, dot


def initialise(panels,pts,recipe):
    span=recipe['pupilSpanMm']
    p,center,px=coordinates(pts,span)
    body=template(recipe)
    surface=Surface(body)
    body=frontal(body,p,(center[1]-panels['front'].top)/px,span)
    cameras(panels,pts,span,surface.smooth(body),surface.tri,body)
    # Choose normal-axis conventions once, against a common starting surface.
    metrics.measure(panels,surface.smooth(body),surface.tri)
    return body,surface,p


def evidence(panels):
    return {key:dict(camera=o.cam.as_array().tolist(),resolution=[o.w,o.h],
                     depth=o.depth is not None,normal=o.normal is not None,
                     fieldOverlap=getattr(o,'ious',None),normalSigns=getattr(o,'signs',None))
            for key,o in panels.items()}


def signed_area(before,after,t):
    def area(v):
        a,b,c=v[t].transpose(1,0,2)
        return np.cross(b-a,c-a)
    n,m=area(before),area(after)
    return float(np.min(dot(n,m)/np.maximum(dot(n,n),1.e-16)))


def safety(before,v,t):
    # Mirror the metre/float32 export before doing the expensive contact test.
    if not np.all(np.isfinite(v)):
        return dict(ok=False,reason='nonfinite')
    test=(v*.001).astype('f').astype(float)*1000
    patch=t[np.maximum(before[t,1],test[t,1]).min(1)>-148]
    ratio=signed_area(before,test,patch)
    if ratio<=0:
        return dict(ok=False,reason='fold',minSignedRatio=ratio)
    count=int(contacts([test],patch,[[0,0]])[0].sum())
    return dict(ok=count==0,minSignedRatio=ratio,intersections=count)


def select(v,delta,gains,loss,check):
    """Finite search with an explicit no-op, preferring less change on ties."""
    baseline=loss(v)
    trials=[]
    best=None
    for gain in gains:
        test=v+gain*delta
        safety=check(test)
        row=dict(gain=gain,safety=safety)
        trials.append(row)
        if not safety['ok']:
            continue
        row['loss']=loss(test) if gain else baseline
        score=metrics.compare(row['loss'],baseline)
        if not np.isfinite(score):
            row['reason']='lost evidence'
            continue
        row['score']=score
        if best is None or (score,abs(gain))<best[:2]:
            best=(score,abs(gain),gain,test)
    if best is None:
        raise ValueError('No valid step '+str(trials))
    return best[3],dict(selected=best[2],trials=trials)


def solve(folder,target,*,bundle_fit=False,final=False,ablate_depth=False,save_cage=False,
          reference=None,calibrate_vault=True,photo_angles=False,level_front=False,
          trace=None):
    from .observations import all_views
    from . import bundle
    atlas,points,meta=(all_views if final else unpack)(folder)
    if photo_angles and 'portrait' not in meta:
        raise ValueError('Photo angle fitting needs direct portrait inputs')
    if level_front and not photo_angles:
        raise ValueError('Frontal levelling requires portrait-only camera fitting')
    if 'portrait' in meta and (not bundle_fit or reference):
        raise ValueError('Direct captures require bundle fitting without a guide')
    if reference and not (bundle_fit and 'guide' in meta['inputs']):
        raise ValueError('Use the independent reference with a guided bundle')
    if reference:
        from .reference import independent, combine
        refs,pts,prior=independent(reference,meta)
        panels=combine(atlas,refs)
    else:
        refs=None
        panels,pts=atlas,points
    if ablate_depth:
        for obs in panels.values():
            obs.depth=None
    if bundle_fit and 'guide' in meta['inputs']:
        bundle.guided_angles(atlas)
    recipe=meta['recipe']
    span=recipe['pupilSpanMm']
    portrait=None
    if 'portrait' in meta:
        from . import camera_fit
        v,surface,p,panels,pts,portrait=camera_fit.initialise(atlas,points,folder,meta,photo_angles,level_front)
        if ablate_depth:
            panels['front'].depth=None
            portrait['evidence']=evidence({'front':panels['front']})
    else:
        v,surface,p=initialise(refs or atlas,pts,recipe)
    if refs:
        from .reference import vault
        from .project import Camera
        correction,diagnosis=vault(refs['front'],atlas['front'],span)
        if not calibrate_vault:
            correction=None
            diagnosis['calibration']=None
        projector=Camera(0,0,1,0,0,vault=correction)
        cameras(atlas,points,span,projector.captured(surface.smooth(v)),surface.tri,
                projector.captured(v))
        for o in atlas.values():
            o.cam.vault=correction
        metrics.measure(atlas,surface.smooth(v),surface.tri)
    report=dict(inputs=meta['inputs'],fit=meta['fit'],jawConfidence=meta['jawConfidence'],
                evidence=evidence(atlas),spanMm=span)
    if portrait:
        report['reference']=portrait
        report['cameraMode']='photo' if photo_angles else 'legacy'
    if refs:
        report['reference']=dict(inputs=prior['inputs'],fit=prior['fit'],initial=evidence(refs),vault=diagnosis)
    report['channels']=metrics.channels(metrics.measure(panels,surface.smooth(v),surface.tri))
    def loss(a,t):
        values=metrics.values(metrics.measure(panels,a,t),report['channels'])
        values['profileMm']=curves.profile_error(a,t,panels,span)
        return values
    def cage(a):
        return loss(surface.smooth(a),surface.tri)
    def observe(label):
        if trace is not None:
            trace(label,surface.smooth(v),surface.tri,panels)
    observe('landmarks')
    report['start']=cage(v)
    if final:
        report['additionalFit']=meta['test']
    if ablate_depth:
        report['ablation']='all depth removed'
    if bundle_fit:
        priors=bundle.priors(atlas)
        if refs:
            anchors=bundle.priors(refs)
        report['initialEvidence']=report['evidence']
        report['volume']=[]
        report['resection']=[]
        for spacing,iters in [(.66,3),(.47,3),(.35,2)]:
            v,steps=solve_volume(v,surface,panels,span,[(spacing,iters)],planes=True)
            observe(f'volume-{spacing}')
            report['volume'].extend(steps)
            poses=bundle.resection(atlas,v,surface,span,priors,steps=2)
            if refs:
                poses['reference']=bundle.resection(refs,v,surface,span,anchors,steps=2)
            report['resection'].append(poses)
            observe(f'cameras-{spacing}')
        report['evidence']=evidence(atlas)
        if refs:
            report['reference']['evidence']=evidence(refs)
    else:
        v,report['volume']=solve_volume(v,surface,panels,span,[(.66,4),(.38,3)])
    report['afterVolume']=cage(v)
    # Evaluate the measured ear correction and normal integration separately.
    def trial(proposal):
        old=surface.smooth(v)
        def safety(a):
            ratio=signed_area(old,surface.smooth(a),surface.tri)
            return dict(ok=ratio>0,minSignedRatio=ratio)
        return select(v,proposal-v,(0.,.5,1.),cage,safety)
    crops=ear_crops(v,panels,span)
    def ear_loss(body):
        return {**cage(body),**field_error(body,surface,panels,span,crops)}
    # The two observations interact. Locate the folds, then measure how
    # much rim correction that particular placement would need.
    aligned,report['earAlignment']=align(v,surface,panels,span,crops)
    best=np.inf
    report['ears']=[]
    base=ear_loss(v)
    for gain in ((0.,.5,1.) if crops else (0.,)):
        u=v+gain*(aligned-v)
        fitted=u.copy()
        info=fit_ears(fitted,surface,panels,span)
        for correction in (0.,.5,1.):
            proposal=u+correction*(fitted-u)
            ratio=signed_area(surface.smooth(v),surface.smooth(proposal),surface.tri)
            row=dict(alignment=gain,rim=correction,minSignedRatio=ratio)
            report['ears'].append(row)
            if ratio<=0:
                continue
            row['loss']=ear_loss(proposal)
            score=metrics.compare(row['loss'],base)
            if np.isfinite(score):
                row['score']=score
                if score<best:
                    best,choice=score,proposal
                    report['earSolution']=dict(alignment=gain,rim=correction,measurements=info)
    if not np.isfinite(best):
        raise ValueError('No valid ear solution')
    v=choice
    observe('ears')
    proposal,report['relief']=integrate(v,surface,panels,span)
    v,report['reliefSearch']=trial(proposal)
    observe('tangent integration')
    from .margins import resolve
    relaxed,eyes=relax_margins(v,p)
    v,report['marginContacts']=resolve(v,relaxed)
    observe('margin cage')
    joints,parts=model(v,report,(panels,span))
    globes=eyeballs(eyes,joints)
    parts.append(globes)
    skin=parts[0]
    if save_cage:
        neutral=skin.v.copy()
    t=skin.t
    if trace is not None:
        trace('second subdivision',skin.v,t,panels)
    front=panels['front']
    def eye_error(a):
        stats=metrics.aperture(front,pts,(a,t),(globes.v,globes.t))
        return 1-float(np.mean([m['iou'] for m in stats]))
    def lip_error(a):
        return lips.measure(a,t,p,span)[1]['meanErrorMm']
    def search(key,move,objective):
        start=skin.v
        skin.v,report[key]=select(start,move,(0.,.5,1.),objective,lambda a:safety(start,a,t))
        if trace is not None:
            trace(key,skin.v,t,panels)
    # Profile residuals and tangent planes constrain different spatial scales.
    search('detailSearch',report.pop('offsets'),lambda a:loss(a,t))
    change,report['profile']=curves.profile(skin.v,t,panels,span)
    search('profileSearch',change,lambda a:loss(a,t))
    if bundle_fit:
        eyes,report['seating']=curves.seat(skin.v,t,eyes,front,pts,span)
        globes=parts[-1]=eyeballs(eyes,joints)
    change,report['lid']=curves.apertures(skin.v,t,globes,front,pts)
    search('lidSearch',change,lambda a:dict(eyeError=eye_error(a),**loss(a,t)))
    change,report['lipsBefore']=lips.closure(skin.v,t,p,span)
    search('lipSearch',change,lambda a:dict(lipErrorMm=lip_error(a),**loss(a,t)))
    # One screened solve at export resolution. Repeated integration would
    # erode the screen penalty and fit high-frequency noise in the maps.
    change,report['projection']=refine(skin.v,t,panels,p,span)
    if report['projection']['faces']:
        search('projectionSearch',change,lambda a:dict(
            lipErrorMm=lip_error(a),eyeError=eye_error(a),**loss(a,t)))
    report['lips']=lips.measure(skin.v,t,p,span)[1]
    report['eyes']=metrics.aperture(front,pts,(skin.v,t),(globes.v,globes.t))
    report['result']=loss(skin.v,t)
    export(target,joints,parts)
    report['sha256']=sha256(target.read_bytes()).hexdigest()
    report['rig']=rig_checks(target,True)
    validate_motion(report['rig'])
    if save_cage:
        cage=target.with_name('cage.npz')
        np.savez(cage,body=v,centres=np.array([c for c,r,i in eyes]),radii=np.array([r for c,r,i in eyes]),
                 rings=np.array([i for c,r,i in eyes]),subdivision=neutral,offsets=skin.v-neutral)
        report['cage']=sha256(cage.read_bytes()).hexdigest()
    return report


def validate_motion(rig):
    for name,row in rig['poses'].items():
        if row['intersections'] or not 0<row['minAreaRatio']<=row['maxAreaRatio']<np.inf:
            raise ValueError('Invalid head or neck pose '+name)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('folder',type=Path)
    args.add_argument('output',type=Path)
    args.add_argument('--bundle',action='store_true',help='Alternate camera and dense surface fitting')
    args.add_argument('--photo-angles',action='store_true',help='Estimate camera angles from the portrait-only sheet before bundle fitting')
    args.add_argument('--level-front',action='store_true',help='Infer front roll from bilateral features and verify on withheld landmarks')
    args.add_argument('--final',action='store_true',help='Refit using all ten panels including evaluation data')
    args.add_argument('--ablate-depth',action='store_true',help='Control run with no depth information')
    args.add_argument('--save-cage',action='store_true',help='Save the HM08 motion cage and residual detail')
    args.add_argument('--reference',type=Path,help='Independent portrait and unguided silhouettes from the same person')
    args.add_argument('--uncalibrated-vault',action='store_true',help='Ablation without guided crown calibration')
    a=args.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    stats=solve(a.folder,a.output/'clay.glb',bundle_fit=a.bundle,final=a.final,
                ablate_depth=a.ablate_depth,save_cage=a.save_cage,reference=a.reference,
                calibrate_vault=not a.uncalibrated_vault,photo_angles=a.photo_angles,level_front=a.level_front)
    (a.output/'report.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print(stats['sha256'],stats['result'])
