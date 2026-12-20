"""Neutral geometry only. Keep the head template separate from sensor fusion."""
import json
from types import SimpleNamespace
import numpy as np
from base import triangles,catmull
from banana import sha
from . import registration,rig,margins
from .anchors import relax_margins
from .surface_fit import place_margins,control_fit


def neutral(source,folder,calibration,images,*,levels=((.48,3),(.28,3),(.16,2)),rim=12.,debug=False):
    """Build one continuous starting surface. No relief or animation."""
    from turnaround import scaled_recipe
    body,p,_,panels,report=registration.load(folder,calibration)
    span=report["span"]
    if len(set(e.name for e in images))!=len(images) or images[0].name!="front":
        raise ValueError("Expected distinct cameras beginning with the front")
    manifest=json.loads((folder/"source.json").read_text())
    inputs=report["inputs"].copy()
    if (report["outlineOnly"] or "guide" in inputs or
            inputs["front"]!=sha(source/"front.png") or manifest["identityFrom"]!="sheet front"):
        raise ValueError("Expected this person's reviewed colour sheet")
    recipe=json.loads((source/"recipe.json").read_text())
    if scaled_recipe(recipe)!=manifest["recipe"]:
        raise ValueError("Changed recipe")
    inputs.update(recipe=sha(source/"recipe.json"))
    stats=dict(inputs=inputs,spanMm=span,calibration=sha(calibration/"cameras.json"),
               cameras={e.name:e.camera.record() for e in images},levels=levels,rim=rim)
    if levels:
        candidate,stats["controls"]=control_fit(body,images,span,levels=levels,rim=rim,debug=debug)
        body,stats["contacts"]=margins.resolve(body,candidate,expand=True)
    relaxed,eyes=relax_margins(body,p)
    body,stats["margins"]=margins.resolve(body,relaxed,expand=True)
    ids,q,_=rig.patches(body)
    v=body[ids]
    for _ in range(2):
        step,q=catmull(len(v),q)
        v=step@v
    skin=SimpleNamespace(v=v,t=triangles(q))
    eyes,globes=place_margins(skin,panels['front'],p,span,eyes,None,stats)
    from depth.shell.clip import crop
    v,t=crop(skin.v,skin.t,1,registration.NECK_CUT*span)
    return (np.vstack([v,globes.v]),np.vstack([t,globes.t+len(v)]),len(v),stats)
