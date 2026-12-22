"""One fitted camera, actual triangle slopes and repeat depth on the retained hollow."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from h3_sample_review import (start, read_front, read, HERE, HOME, front, atomic, encode, digest, fit)
from h3_contact_review import Study, margin
from h3_sensor_bounds import contradiction
from h3_range_balance import repeated_depth
from h3_sensor_fit import support, lift
import h3_balance_review as review
import h3_coupled_fit as coupled
from depth.integration import fringe, ray_height
from depth.section import Portrait

PIN = "coupled-fit.json"
LABELS = {
    "previous": ("Carried depths", "Keep Contact's axial depths and change the camera. The other rows fit the same photo in this camera."),
    "body": ("Body only", "Use the whole-frame maps for shape. Keep the same outline. Compare the lower lid before trusting the whole-front score."),
    "narrow": ("Short reach", "Use the five tight windows at 3 mm and split the four finger contacts. Compare with Carried depths to isolate the new solve."),
    "detail": ("Long reach", "Use the same solver with 8 mm reach. Compare the eyelids, finger creases and cover edges."),
    "planes": ("Triangle planes", "Solve the actual directions of both triangles of each base cell in the fitted camera. Keep the 5 mm range anchor and 3 mm detail corrections."),
    "paired": ("Closer range", "Use the same triangle calculation with a stronger depth anchor and a steeper penalty for large turns. Keep the same 3 mm detail corrections."),
}
OPTIONS = {"planes":{}, "paired":dict(weight=.55,length=.0032,knee=.005,gain=96.)}


def transfer(study):
    """Hold the earlier projected positions and depths fixed, including split edges."""
    old = study.base["methods"]["contact"]
    row,mesh,supports = front.restore(old)
    if row["glb"]!=study.pin["methods"]["contact"]["mesh"]:
        raise ValueError("Check prior contact export")
    prior = Portrait(**row["frames"][0]["camera"])
    view = study.trial.view
    model = lift(mesh,prior,view.camera,logarithmic=False)
    z = np.zeros_like(view.z)
    z[study.contact] = mesh.xyz[:int(study.contact.sum()),2]
    return model,supports,z,dict(method="previous",source=old["build"])


def body(study):
    v = study.chart
    mask = study.contact
    fitted = front.geometry(v,mask,int((v.valid&~mask).sum()))
    initial = fringe.extend(study.initial,fitted.normal,mask,fitted.valid,v.camera.scale)
    model,supports,h,info = fit.source.stamp(replace(study.photo,view=fitted),initial,{})
    model,info["contour"] = support.contour.trace(fitted,model,study.solver.folder)
    model,info["rim"] = margin.positions(fitted,model,study.sensors)
    info.update(method="body",anchor=study.anchor)
    camera = study.trial.view.camera
    return (lift(model,v.camera,camera,logarithmic=True),supports,
            ray_height.decode(camera,h.astype(float)).astype("f"),info)


def experiment():
    solver,pins,_,_,_ = start("feather")
    amount,estimation = coupled.estimate(read_front(solver.spec),solver)
    study = Study("contact-fit",amount)
    if study.pins!=pins:
        raise ValueError("Changed original during lens estimation")
    return study,estimation


def publish(study, estimation, methods, masks, choice):
    v = study.trial.view
    repeat = replace(v,z=repeated_depth(study.solver,v))
    def checks(field):
        return [contradiction(field,margin=eps) for eps in (0.,.001)]
    relief = dict(study.base["relief"],methods={},offsetChecks=checks(repeat))
    charts = {k:front.read_build(HOME,r["build"])["diagnostic"]["chart"] for k,r in methods.items()}
    camera = dict(study.optics,slopeFit=estimation,charts=charts,
                  parallelReport=study.base["optics"]["parallelReport"],parallelMethod="fingers")
    base = dict(study.base,optics=camera,contradictions=checks(v))
    result = review.compare(study.cache,study.trial,study.solver,study.plan,study.pins,study.book,base,
                            relief,methods,{},masks,methods,choice,study.pin["report"])
    return dict(result,optics=camera)


def compare():
    study,info = experiment()
    masks = dict.fromkeys(LABELS,study.contact)
    methods = {}
    code = digest(Path(__file__))
    for key,label in LABELS.items():
        note = None
        initial = study.initial
        if key in OPTIONS:
            initial,note = coupled.anchor(study,**OPTIONS[key])
        def solve():
            if key=="previous":
                return transfer(study)
            if key=="body":
                return body(study)
            return study.form(key,initial,masks[key],length=.008 if key=="detail" else .003,
                              sensors=study.sensors,note=note)
        methods[key] = study.build(key,label,masks[key],solve,dict(parent=study.pin["report"],
                                   camera=info,fit=note,code=code))
    return publish(study,info,methods,masks,"paired")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Changed fitted planes or exported triangles")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=paired&before=1&versus=narrow")
