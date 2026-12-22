"""Reconcile two depth estimates while preserving repeated turns on one front."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
from scipy import ndimage

import h3_confirmed_detail as detail
import h3_jaw_fit as fold
from h3_contact_review import Study, read, HERE, atomic, encode, digest, front
from h3_coupled_review import coupled, OPTIONS
from h3_range_balance import repeated_depth, registration_bias
from depth.integration import ray_height, turns

PIN = "confirmed-fit.json"
LABELS = {
    "midpoints": ("Edge midpoints", "Start each correction exactly on its triangle. Compare with Traced fold at the upper lid and the fingers."),
    "bends": ("Shared turns", "Give a tight crop more weight where the full frame bends the same way. Keep the earlier depth anchor. Compare with Edge midpoints."),
    "bounded": ("Bounded depth", "Limit the pull of a single depth reading in the interior. Keep the same turn check. Compare with Shared turns."),
}


def bounded(study):
    """Cap registration drift over one decoder cycle. Preserve the earlier fringe."""
    v = study.trial.view
    camera = v.camera
    def solve(path):
        repeated = repeated_depth(study.solver,v)
        residual = registration_bias(v.z,repeated,v.valid)
        interior = turns.ramp(ndimage.distance_transform_edt(v.valid),4,12)
        # One stamp sample is about 0.9 mm on Orla. Stay inside that
        # distance even on large differences in the depth origin.
        step = 1./camera.scale
        shift = .55*residual
        shift += interior*(.9*step*np.tanh(residual/(.9*step))-shift)
        cos = ray_height.slopes(camera,v.normal,v.z.shape)[0][...,2]
        length = (.0032-.00065*interior*np.clip(cos,0.,1.))[v.foreground]
        job = coupled.assemble(v,study.initial,repeated,weight=0.,length=length,knee=.005,gain=96.)
        job.reference += shift[v.foreground]*camera.scale
        q,costs = job.solve(6)
        height = np.zeros_like(v.z)
        height[v.foreground] = ray_height.encode(camera,q)
        np.save(path/"range.npy",height,allow_pickle=False)
        return dict(costs=costs,limitMm=round(900.*step,6))
    code = [Path(__file__),Path(turns.__file__),Path(coupled.__file__),Path(fold.projective.__file__),
            HERE/"h3_range_balance.py"]
    sig = dict(anchor=study.anchor["key"],camera=camera.record(),samples=study.pin["samples"],
               code={p.name:digest(p) for p in code})
    folder,note = study.cache.stage("Bounded registration",sig,solve)
    return np.load(folder/"range.npy",allow_pickle=False),dict(key=folder.name,**note)


def build(study, key, initial, note, inputs):
    mask = study.contact
    def solve():
        refine = partial(detail.refine,adaptive=key!="midpoints")
        source,marks,_,info = study.form(key,initial,mask,sensors=study.sensors,note=note,refine=refine)
        result,support,h,info["jaw"] = fold.fit(study.trial.view,source,marks,mask,inputs,
                                                   separate=True,follow=True,length=.012)
        return result,support,h,info
    modules = (fold,fold.crease,fold.projective,detail,detail.screened,turns,coupled)
    code = [Path(__file__),*[Path(module.__file__) for module in modules]]
    signature = dict(parent=study.pin["report"],anchor=note,code={p.name:digest(p) for p in code})
    return study.build(key,LABELS[key],mask,solve,signature)


def experiment():
    previous = read(HERE/"coupled-fit.json")
    study = Study("jaw-fit",previous["optics"]["factor"])
    if (study.base["optics"]["camera"]!=previous["optics"]["camera"] or
            study.pin["baseline"]!=previous["report"] or study.pin["choice"]!="follow"):
        raise ValueError("Check jaw and camera inputs")
    return study


def compare():
    study = experiment()
    keep = ("previous","body","narrow","detail","follow")
    inputs = fold.inputs(study)
    initial,note = coupled.anchor(study,**OPTIONS["paired"])
    extra = {}
    for key in LABELS:
        if key=="bounded":
            initial,note = bounded(study)
        extra[key] = build(study,key,initial,note,inputs)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"bounded")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different reloaded hollow or measurements")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run="+measured["choice"]+"&before=1&versus=follow")
