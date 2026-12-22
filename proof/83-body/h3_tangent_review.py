"""Does fading the displacement create a fold beside the feature?"""
import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from h3_sample_review import read, read_build, BANK, HERE, front, atomic, encode, digest
import h3_edge_detail as detail
import h3_line_detail as line
import h3_diagonal_review as diagonal
from depth.integration import tangents


PIN = "tangent-fit.json"
LABELS = {
    "linear": ("Linear directions", "Mix the old and measured direction by mean corner confidence. Solve heights once. Leave the resulting displacement intact."),
    "tangent": ("Weighted directions", "Use the square root of confidence for the direction change. Inspect the skin below the nostrils, then the lips and fingers. All body cells and open edges stay fixed."),
}


def control(study, doc, key):
    pin = read(HERE/(doc+"-fit.json"))
    if pin["samples"]!=study.pin["samples"] or pin["source"]!=study.pin["source"]:
        raise ValueError("Different front observations")
    table = read_build(BANK,pin["report"])["front"]
    if table["optics"]["camera"]!=study.optics["camera"]:
        raise ValueError("Different projection")
    item = table["methods"][key]
    row,mesh,marks = front.restore(item)
    if row["glb"]!=pin["methods"][key]["mesh"] or item["build"]!=pin["methods"][key]["build"]:
        raise ValueError("Different starting geometry")
    return item,mesh,marks


def solve(study, key, fixed, original, broad):
    _,source,flags = fixed
    _,control,ref = original
    _,body,support = broad
    if key not in LABELS or not np.array_equal(ref,support):
        raise ValueError("Different support or method")
    ring = detail.pinned.boundary(source.faces,len(source.xyz))
    adjust = partial(tangents.transfer,linear=key=="linear")
    weights = line.evidence(study,incidence=False)
    variant,marks,info = detail.refine(study,source,flags,ring,subdivide=True,
                                       evidence=weights,transfer=adjust)
    if not np.array_equal(variant.faces,control.faces) or not np.array_equal(marks,ref):
        raise ValueError("Topology or supported vertices changed")
    positions,edited = tangents.local_edit(control.xyz,variant.xyz,body.xyz)
    if not edited.any() or edited[ring].any():
        raise ValueError("Missing or overlapping detail edit")
    ids = np.any((control.faces!=body.faces),axis=1)
    if edited[body.faces[ids]].any() or edited[control.faces[ids]].any():
        raise ValueError("A local edit changed the surface at a body diagonal")
    mask = study.contact
    intended = np.zeros_like(study.trial.view.z)
    intended[mask] = positions[:int(mask.sum()),2]
    return replace(body,xyz=positions),support,intended,dict(method=key,patches=info,
        edited=int(edited.sum()),fixed=int((~edited).sum()))


def compare():
    study = diagonal.experiment()
    fixed = control(study,"edge","fixed")
    original = control(study,"line","lines")
    broad = control(study,"diagonal","corner")
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {"corner":broad[0]}
    files = [Path(__file__),Path(tangents.__file__),Path(detail.__file__),Path(detail.pinned.__file__),
             Path(detail.projective.__file__),Path(line.__file__),Path(line.lines.__file__),
             HERE/"h3_refine.py",HERE/"h3_front_folds.py"]
    # Use verified geometry ids, independent of the order of earlier studies.
    meshes = [read(HERE/(doc+"-fit.json"))["methods"][key]["mesh"]
              for doc,key in (("edge","fixed"),("line","lines"),("diagonal","corner"))]
    sig = dict(controls=meshes,
               code={p.name:digest(p) for p in files})
    for key,label in LABELS.items():
        generate = partial(solve,study,key,fixed,original,broad)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"tangent")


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
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=tangent&before=1&versus=corner")
