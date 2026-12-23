"""Audit the reloaded finger geometry and every previous measured body point."""
import numpy as np
from scipy.spatial import cKDTree

import h3_bends_audit as parent
from h3_bends_audit import prior, read, HERE, control
from h3_seams_review import fit, LABELS, PIN
from h3_seams_reserve import PIN as RESERVED

FILE = "seams-checks.json"
MENU = "seams-sections-study.json"
SIGNED = "seams-sections.json"


def audit(pin, sections, reserve):
    if (pin["source"]!=reserve["photo"] or pin["samples"]!=reserve["samples"] or
            reserve["train"]["offsets"]!=[0,2] or reserve["test"]["offsets"]!=[1,3] or
            reserve["methods"]["bends"]!=read(HERE/parent.RESERVED)["methods"]["bends"]):
        raise ValueError("Check offset controls")
    study = prior.diagonal.experiment()
    _,mesh,_ = control(study,"bends","bends")
    view = study.trial.view
    chart = view.camera.project(mesh.xyz)
    rim = np.zeros(len(chart),bool)
    rim[fit.pinned.boundary(mesh.faces,len(rim))] = True
    allow = np.zeros_like(rim)
    for name in fit.HANDS:
        field,_,box = study.fields[name]
        r = max(opt.reach for opt in fit.METHODS.values())
        ids,_,_,pairs = fit.part(view,mesh,chart,rim,field,box,r)
        distance = cKDTree(chart[pairs,:2].mean(axis=1)).query(chart[ids,:2])[0]
        allow[ids] = (distance<r)&~rim[ids]
        allow[pairs] = True
    inspect,inferred = prior.audit(study,pin,reserve["methods"],patch=dict(keys=LABELS,mesh=mesh,allow=allow))
    previous = read(HERE/parent.FILE)
    # The edge table was added to the inspector after the common audit was sealed.
    # Require it to match that separate report before checking the shared fields.
    inspected = parent.read_build(parent.BANK,read(HERE/"bends-study.json")["report"])["front"]
    if previous.pop("turns")!=inspected["refinement"]["turns"]:
        raise ValueError("Different previous edge measurements")
    result,paper = prior.compare(pin,study=study,refined=tuple(LABELS),prior=previous,
                                 audited=read(HERE/parent.MENU),adjacent=inspect,inferred=inferred)
    before = previous["geometry"]["bends"]
    source = previous["fans"]["bends"]["shift"]
    for key in LABELS:
        record = result["geometry"][key]
        row = result["fans"][key]["shift"]
        if (not row["rimChange"] or row["rimChange"]>(allow&rim).sum() or
                record!=dict(before,moved=before["moved"]+row["rimChange"]) or
                any(row["parts"][k]!=source["parts"][k] for k in ("head","foot0","foot1"))):
            raise ValueError("Changed protected regions")
    return result,prior.publish(paper,sections,read(HERE/parent.MENU))


if __name__=="__main__":
    parent.run(__doc__,audit,(*parent.PROFILES,*LABELS),fit.MAIN,PIN,SIGNED,RESERVED,FILE,MENU)
