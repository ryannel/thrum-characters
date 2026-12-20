"""Adapt the common multiview surface fit to HM08 and its motion cage."""
import numpy as np
from scipy import sparse
from base import triangles, catmull, ramp
from banana import sha
from conform import neighbor
from depth.shell.deform import fit_controls, fit_relief
from . import registration, rig, margins, curves, lips, depth_fit, metrics, volume
from .assemble import save
from .anchors import relax_margins
from .fit import select, safety, validate_motion
from .verify import rig_checks


def control_fit(raw, images, span, *, levels, rim, debug):
    patch=rig.Surface(raw)
    gather=sparse.csr_matrix((np.ones(len(patch.ids)),(np.arange(len(patch.ids)),patch.ids)),
                             shape=(len(patch.ids),len(raw)))
    project=patch.S@gather
    v=project@raw
    freedom=ramp(-2.2,-1.62,v[:,1]/span)
    pins=.35*depth_fit.anchors(raw)
    def lattice(v,step):
        return volume.controls(v,patch.ids,step,span)
    return fit_controls(raw,project,patch.tri,images,span,lattice,freedom,pins,
                        levels=levels,rim=rim,debug=debug)


def detail(body,skin,images,span,*,passes,debug):
    """Project through the export subdivision. Include the same mouth and lid locks."""
    ids,q,_=rig.patches(body)
    S,first=catmull(len(ids),q)
    U,last=catmull(S.shape[0],first)
    U=U.tocsr()
    mid=S@body[ids]
    if not np.array_equal(triangles(last),skin.t) or not np.allclose(U@mid,skin.v):
        raise ValueError("Surface topology does not match the cage")
    w=neighbor(len(mid),first)
    cutoff=ramp(-2.18,-1.74,mid[:,1]/span)
    support=S@depth_fit.anchors(body)[ids]
    for _ in range(5):
        support=np.maximum(support,.86*(w@support))
    free=np.clip(cutoff*(1.-support),0.,1.)
    # Work in the one-subdivision basis used by the face animation. Moving
    # a support follows the same path into both the clay and moving skin.
    low=triangles(first)
    faces=registration.head_triangles(skin.v,skin.t,span)
    stats=[]
    start=mid
    from .strain import limit
    for pitch,reach,mix,smooth in passes:
        delta,info=fit_relief(mid,low,images,span,free,pitch=span*pitch,reach=reach,
                              mix=mix,smoothing=smooth)
        change,info["strain"]=limit(mid,low,delta,free<.001,bound=.51)
        moved,info["safety"]=margins.backtrack(mid,mid+change,U,faces,w,expand=True)
        mid=moved
        stats.append(info)
        if debug: print("Relief",info,flush=True)
    return U@(mid-start),stats


def place_margins(skin,front,points,span,eyes,joints,stats):
    eyes,stats['seating']=curves.seat(skin.v,skin.t,eyes,front,front.points,span)
    if joints is None:
        from types import SimpleNamespace
        v,t=rig.eye_geometry(eyes)
        globes=SimpleNamespace(v=v,t=t)
    else:
        globes=rig.eyeballs(eyes,joints)
    def apertures(a):
        return metrics.aperture(front,front.points,(a,skin.t),(globes.v,globes.t))
    def eye_error(v):
        return dict(error=float(1-np.mean([row['iou'] for row in apertures(v)])))
    def lip_error(v):
        return dict(error=lips.measure(v,skin.t,points,span)[1]['meanErrorMm'])
    def place(move,objective):
        before=skin.v
        return select(before,move,(0.,.5,1.),objective,lambda a:safety(before,a,skin.t))
    change,stats['lid']=curves.apertures(skin.v,skin.t,globes,front,front.points)
    skin.v,stats['lidSearch']=place(change,eye_error)
    change,stats['lip']=lips.closure(skin.v,skin.t,points,span)
    skin.v,stats['lipSearch']=place(change,lip_error)
    stats['lips']=lips.measure(skin.v,skin.t,points,span)[1]
    stats['eyes']=apertures(skin.v)
    return eyes,globes


def fit(source,folder,calibration,images,dest,*,levels=((.48,3),(.28,3),(.16,2)),rim=12.,
        passes=((.015,.104,.72,4),(.009,.051,.77,2)),debug=False):
    """Return the same checked motion cage and sculpt used by the Thrum actor."""
    raw,points,_,panels,report=registration.load(folder,calibration)
    span=report["span"]
    if len(set(e.name for e in images))!=len(images) or images[0].name!="front":
        raise ValueError("Expected distinct cameras beginning with the front")
    import json
    manifest=json.loads((folder/"source.json").read_text())
    inputs=report["inputs"].copy()
    if (report["outlineOnly"] or "guide" in inputs or
            inputs["front"]!=sha(source/"front.png") or manifest["identityFrom"]!="sheet front"):
        raise ValueError("Expected this person's approved single sheet")
    from turnaround import scaled_recipe
    recipe=json.loads((source/"recipe.json").read_text())
    if scaled_recipe(recipe)!=manifest["recipe"]:
        raise ValueError("Changed recipe")
    inputs.update(recipe=sha(source/"recipe.json"))
    stats=dict(inputs=inputs,spanMm=span,fit=manifest["fit"],calibration=sha(calibration/"cameras.json"),
               cameras={e.name:e.camera.record() for e in images},
               method="Shared multiview HM08 surface",published=False,
               settings=dict(levels=levels,rim=rim,passes=passes))
    if len(images)==len(panels) and set(panels)==set(stats["cameras"]):
        stats["additionalFit"]=manifest["test"]
    candidate,stats["controls"]=control_fit(raw,images,span,levels=levels,rim=rim,debug=debug)
    body,stats["contacts"]=margins.resolve(raw,candidate,expand=True)
    relaxed,eyes=relax_margins(body,points)
    body,stats["margins"]=margins.resolve(body,relaxed,expand=True)
    joints,parts=rig.model(body,stats)
    skin=parts[0]
    neutral=skin.v.copy()
    if passes:
        change,stats["integrated"]=detail(body,skin,images,span,passes=passes,debug=debug)
        skin.v,stats["detailGuard"]=depth_fit.guarded(skin.v,skin.t,change)
    eyes,globes=place_margins(skin,panels["front"],points,span,eyes,joints,stats)
    parts.append(globes)
    dest.mkdir(parents=True,exist_ok=True)
    target=dest/"clay.glb"
    rig.export(target,joints,parts)
    stats["sha256"]=sha(target)
    stats["rig"]=rig_checks(target,True)
    validate_motion(stats["rig"])
    cage=dest/"cage.npz"
    np.savez(cage,body=body,centres=np.array([c for c,r,i in eyes]),radii=np.array([r for c,r,i in eyes]),
             rings=np.array([i for c,r,i in eyes]),subdivision=neutral,offsets=skin.v-neutral)
    stats["cage"]=sha(cage)
    save(dest/"report.json",stats)
    return stats
