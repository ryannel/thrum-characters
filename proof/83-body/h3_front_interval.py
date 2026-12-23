"""Probe common depth displacement on the existing open camera rays."""
import argparse
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

import h3_broad_fit as broad
import h3_depth_reserve as reserve
from h3_broad_reserve import baseline
from h3_front_limits import current, HERE, read, front, atomic, encode, Surface, read_front
from h3_hollow import rays
from h3_shift_fit import range_shift, region as inputs, turns
from h3_patch_controls import disagreement, fixture
from h3_balance_checks import ripple
from depth.integration import ray_height

FILE = "front-interval.json"
# Method, reach, knee, vote for the original depth when there is no overlap.
TRIALS = dict(common=("common",5.,1.5,0.), overlap=("interval",4.,.77,0.),
              weak=("interval",4.,.8,.08), strong=("interval",3.,.85,.17))


def target(old, first, mean, scale, method, knee, vote):
    """Propose a shift in pitches. Assume no knowledge of the held pair."""
    if (method not in ("common","interval") or not 0.<knee<np.inf or
            not 0.<=vote<=1. or not old.size or first.shape!=old.shape or
            mean.shape!=old.shape or scale.shape!=old.shape or np.min(scale)<=0. or
            not all(np.isfinite(v).all() for v in (old,first,mean,scale))):
        raise ValueError("Check displacement inputs")
    a,b = first-old,mean-old
    if method=="common":
        return np.maximum(0.,np.minimum(a,b))+np.minimum(0.,np.maximum(a,b))
    # Approximate a 1 mm axial interval at the incoming ray, in pitches.
    # Aim inside the overlap, taper large residuals and use a separate
    # fallback for incompatible readings. The audit uses exact metres.
    centre = .5*(a+b)
    radius = scale-.5*np.abs(a-b)
    shift = np.sign(centre)*np.maximum(0.,np.abs(centre)-np.maximum(radius,0.)*.78)
    return np.where(radius>0.,shift/(1.+(shift/knee)**2),vote*np.tanh(a))


def proposal(data,trial):
    method,reach,knee,vote = TRIALS[trial]
    p,z = data["camera"],data["z"]
    use = data["envelope"]>0.
    old,first,mean = [ray_height.encode(p,data[k][use].astype(float))*p.scale
                      for k in ("z","first","repeated")]
    scale = p.scale*.001/(1.-p.inverse_distance*z[use])
    delta = target(old,first,mean,scale,method,knee,vote)
    anchor = z.copy()
    anchor[use] = ray_height.decode(p,(old+delta)/p.scale)
    options = range_shift.Options(direct=True,reach=reach,penalty=180. if method=="common" else 100.)
    return range_shift.fit(**dict(data,first=anchor,repeated=anchor),options=options)


def interior(study,mesh):
    data = inputs(study,mesh)
    _,active = broad.region(study,mesh)
    allowed = np.zeros_like(study.contact)
    allowed[study.contact] = active[:int(study.contact.sum())]
    ramp = turns.ramp(ndimage.distance_transform_edt(allowed),0.,10.)
    data["envelope"] = np.minimum(data["envelope"],ramp)
    data["tight"] = None
    return data,active


def solve(study,mesh,marks,setup,trial):
    data,active = setup
    movable,out,note = proposal(data,trial)
    # A vertex on an integer ray can reproject just off that integer
    # after float32 export. A nonzero interpolated envelope is insufficient.
    select = active[movable]
    idx = movable[select]
    xyz = mesh.xyz.copy()
    xyz[idx] = data["camera"].unproject(np.column_stack((data["chart"][idx,:2],out[select]))).astype("f")
    edited = (xyz!=mesh.xyz).any(axis=1)
    if not edited.any() or not np.isfinite(xyz).all() or (edited&~active).any():
        raise ValueError("A correction crossed into protected detail")
    note.update(moved=int(edited.sum()),trial=trial,maxMm=round(1000.*float(
        np.max(np.abs(xyz[:,2]-mesh.xyz[:,2]))),6))
    heights = np.zeros_like(study.trial.view.z)
    heights[study.contact] = xyz[:int(study.contact.sum()),2]
    return replace(mesh,xyz=xyz),marks,heights,note


def reserved():
    def add(study,folder,check,held):
        mesh,marks,export = baseline(study,folder,check,"guardedshift")
        setup = interior(study,mesh)
        for key in TRIALS:
            test,flags = export(key,*solve(study,mesh,marks,setup,key))
            if not np.array_equal(test.xyz[~setup[1]],mesh.xyz[~setup[1]]) or not np.array_equal(flags,marks):
                raise ValueError("Moved protected vertices during reserved replay")
        return {}
    with tempfile.TemporaryDirectory(dir=front.DEST) as work:
        result = reserve.compare(work,also=add)
    table = result["methods"]
    if table["guardedshift"]!=read(HERE/"shift-reserve.json")["guardedshift"]["surface"]:
        raise ValueError("Different two-offset control")
    return {k:table[k] for k in ("guardedshift",*TRIALS)}


def measures():
    study = current("guardedshift")
    study.contact = study.mask
    study.trial = SimpleNamespace(view=study.view)
    study.photo = read_front(study.solver.spec)
    mesh = study.mesh
    data,active = interior(study,mesh)
    def score(other):
        view = study.view
        hit,_,z = view.render(other.xyz,other.faces)
        if not np.array_equal(hit>=0,study.mask):
            raise ValueError("Coverage changed")
        seen = view.valid&study.mask
        def error(ref):
            return np.percentile(abs(z[seen]-ref[seen])*1000.,[50,95,100]).round(6).tolist()
        mean = data["repeated"]
        return dict(quality=rays(view,other,study.mask,mean),band=ripple(z,seen),
                    firstMm=error(view.z),meanMm=error(mean))
    table = dict(guardedshift=score(mesh))
    if table["guardedshift"]["quality"]!=study.quality:
        raise ValueError("Different surface measurements")
    with tempfile.TemporaryDirectory(dir=front.DEST) as work:
        path = Path(work)/"candidate.glb"
        for key in TRIALS:
            edited,marks,_,note = solve(study,mesh,study.support,(data,active),key)
            edited.export(path,marks)
            loaded,flags = Surface.reload(path)
            if (not np.array_equal(loaded.xyz[~active],mesh.xyz[~active]) or
                    not np.array_equal(loaded.faces,mesh.faces) or not np.array_equal(flags,marks)):
                raise ValueError("Different detail after reload")
            table[key] = dict(score(loaded),change=note)
            print(key,table[key]["quality"]["allThree"][0],flush=True)
    return dict(study.receipt,allowed=int(active.sum()),measures=table)


def controls(case,truth):
    result = {}
    for trial in TRIALS:
        idx,out,_ = proposal(case,trial)
        e = np.abs(out-truth.ravel()[idx])*1.e6
        result[trial] = np.percentile(e,[50,95,100]).round(5).tolist()
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = measures()
    measured.update(bump=controls(*disagreement()),portrait=controls(*fixture()),reserved=reserved())
    if args.check:
        if measured!=read(HERE/FILE):
            raise ValueError("Changed depth interval experiment")
    else:
        atomic(front.DEST/FILE,encode(measured))
