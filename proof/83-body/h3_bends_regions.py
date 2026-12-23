"""Swap complete independently solved regions and score the resulting GLB again."""
import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path
import numpy as np

from h3_bends_review import control, diagonal, atomic, read, encode, digest, front, HERE, PIN
from h3_front_extend import append
from h3 import SIZE

FILE = "bends-regions.json"
NAME = "handsbend"
LABEL = ("Hands only", "Use the same finger fit. Both feet keep the previous solution.")


def choose(view,fields,parent,second,requested):
    if (not requested or set(requested)-set(fields) or not np.array_equal(parent.faces,second.faces)
            or not np.array_equal(parent.prior,second.prior)):
        raise ValueError("Check region names and shared topology")
    xy = view.camera.project(parent.xyz)[:,:2]
    h,w = view.z.shape
    u,v = (xy+.5).T*np.array([SIZE[0]/w,SIZE[1]/h])[:,None]
    allowed = np.zeros(len(xy),bool)
    other = np.zeros(len(xy),bool)
    for name,(_,_,(a,b,c,d)) in fields.items():
        band = (u>a)&(u<c)&(v>b)&(v<d)
        if name in requested:
            allowed |= band
        else:
            other |= band
    moved = np.any(parent.xyz!=second.xyz,axis=1)
    if (not (moved&allowed).any() or not (moved&other).any() or
            (moved&(allowed==other)).any() or
            ((allowed&moved)[parent.faces].any(1)&(other&moved)[parent.faces].any(1)).any()):
        raise ValueError("Ambiguous or linked regions")
    return moved&allowed


def propose(study,parent,second,marks):
    v,mask = study.trial.view,study.contact
    ids = choose(v,study.fields,parent,second,("hand0","hand1"))
    xyz = parent.xyz.copy()
    xyz[ids] = second.xyz[ids]
    heights = np.zeros_like(v.z)
    heights[mask] = xyz[:int(mask.sum()),2]
    return (replace(parent,xyz=xyz),marks,heights,
            dict(method=NAME,moved=int(ids.sum()),hands="bends",feet="banks"))


def compare():
    study = diagonal.experiment()
    ref,parent,marks = control(study,"banks","banks")
    link,second,support = control(study,"bends","bends")
    if not np.array_equal(marks,support):
        raise ValueError("Check sensor support")
    change = dict(code=digest(Path(__file__)),hands=link["build"],feet=ref["build"])
    item = study.build(NAME,LABEL,study.contact,partial(propose,study,parent,second,marks),change)
    old = read(HERE/PIN)
    result = append(study,old,{NAME:item},NAME)
    original = old["methods"]["banks"]
    for part in ("hand0","hand1","foot0","foot1","head"):
        source = old["methods"]["bends"] if part.startswith("hand") else original
        if result["methods"][NAME]["regions"][part]!=source["regions"][part]:
            raise ValueError("A local comparison changed outside its region")
    for score in ("depth","normal","offset","both","allThree"):
        second = result["methods"][NAME][score]
        if len(second)!=3:
            raise ValueError("Missing complete score")
    return dict(anchor=old["report"],build=ref["build"],report=result["report"],
                source=result["source"],samples=result["samples"],hands=result["methods"][NAME])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/FILE):
            raise ValueError("Changed hand comparison")
    else:
        atomic(front.DEST/FILE,encode(measured))
    print("Hand comparison",measured["hands"]["build"])
