"""Only change intact cell diagonals on the front, then reopen the same GLB vertices."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from h3_contact_review import Study, read, HERE, atomic, encode, digest, front
from h3_fan_review import PIN as BASE, fit
from depth.integration import diagonals


PIN = "diagonal-fit.json"
LABELS = {
    "length": ("Shortest diagonal", "Keep all vertex positions. Divide each intact body square along the shorter 3D diagonal. Keep the centre shift below a quarter sample."),
    "corner": ("Angle choice", "Choose the diagonal with the smaller worst error among six corner directions. Keep every vertex fixed. Skip cuts, close-ups and large changes at the centre."),
}


def experiment():
    prev = read(HERE/"coupled-fit.json")
    study = Study(Path(BASE).stem,prev["optics"]["factor"])
    if (study.base["optics"]["camera"]!=prev["optics"]["camera"] or
            study.pin["baseline"]!=read(HERE/"line-fit.json")["report"] or
            study.pin["choice"]!="cycle"):
        raise ValueError("Check prior camera and depth fit")
    return study


def squares(study, mesh):
    v = study.trial.view
    fit.registered(v.camera,mesh.xyz,study.contact)
    free = fit.free_area(v.valid.shape,study.contact,v.valid,[r[2] for r in study.fields.values()])
    return diagonals.cells(mesh.faces,study.contact,free)


def solve(study, mesh, marks, cells, method):
    v = study.trial.view
    faces,flip,delta = diagonals.choose(v.camera,mesh.xyz,mesh.faces,cells,
                                       v.normal[study.contact],method=method)
    if not flip.any():
        raise ValueError("No alternative diagonal")
    info = dict(method=method,cells=len(flip),flipped=int(flip.sum()),fixed=len(mesh.xyz),
                protected=int(np.sum(delta>.25/v.camera.scale)),
                crossingMm=np.percentile(delta[flip]*1000,[50,95,100]).round(6).tolist())
    chart = np.zeros_like(v.z)
    chart[study.contact] = mesh.xyz[:int(study.contact.sum()),2]
    return replace(mesh,faces=faces),marks,chart,info


def compare():
    study = experiment()
    keep = ("previous","body","narrow","detail","follow","cycle")
    row,mesh,marks = front.restore(study.base["methods"]["cycle"])
    if row["glb"]!=study.pin["methods"]["cycle"]["mesh"]:
        raise ValueError("Changed depth surface")
    cells = squares(study,mesh)
    files = [Path(__file__),Path(fit.__file__),Path(diagonals.__file__)]
    sig = dict(parent=study.pin["report"],code={p.name:digest(p) for p in files})
    extra = {}
    for key,label in LABELS.items():
        extra[key] = study.build(key,label,study.contact,lambda:solve(study,mesh,marks,cells,key),sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"corner")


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
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=corner&before=1&versus=cycle")
