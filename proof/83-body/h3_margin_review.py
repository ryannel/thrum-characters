"""Publish the whole-frame, three-window and five-window controls on one grid."""
import argparse
from pathlib import Path
import numpy as np

from h3_front_observe import HERE, RUN, front, atomic, read, encode, digest
import h3_front_branch as branch
import h3_front_margin as solve
import h3_transfer_audit as audit
from h3_transfer_review import code as base_code
from h3_rim_review import PIN as OUTLINE

PIN=HERE/"front-margin.json"
METHODS=dict(
    whole=("Full body","Only whole-frame predictions on the same fine grid as the two window trials.",solve.WHOLE),
    three=("Face + hands","Admit the local face slopes at strong turns and hand slopes to the edge. Feet still use full-frame normals.",solve.THREE),
    five=("Add feet","Also admit registered slopes from two windows of the feet. Check the toe gaps and foot tilt.",solve.FIVE),
)


def generate():
    prior=branch.previous()
    photo=front()
    old=prior["front"]["methods"]
    outline=read(OUTLINE)["review"]
    previous=branch.read_build(branch.BANK,outline["report"])["front"]["methods"]["rim"]
    methods=dict(previous=old["previous"],rim=previous)
    cache=branch.Cache(branch.HOME,False)
    signature=dict(original=base_code(),code=digest(Path(__file__)),
                   fit=digest(Path(solve.__file__)),rim=digest(Path(solve.contour.__file__)))
    for k,(label,note,parts) in METHODS.items():
        methods[k]=branch.derive(cache,photo,k,old["range"],signature,label,note,
            lambda p,item:solve.sculpt(p,parts))
    return branch.pack(prior,methods,"three")


def compare(pin):
    photo=front()
    study=branch.read_build(branch.BANK,pin["report"])["front"]
    v=photo.view
    z4,_=solve.previous.range_field(v)
    results={}
    controls=None
    for name in ("rim",*METHODS):
        item=study["methods"][name]
        row,mesh,support=branch.restore(item)
        if name in METHODS:
            check=(mesh.xyz[:,:2],mesh.faces,support)
            if controls is None:
                controls=check
            if any(not np.array_equal(a,b) for a,b in zip(controls,check,strict=True)):
                raise ValueError("Different rays, topology or support")
        results[name]=audit.evaluate(name,item,v,z4)
    if results["three"]["regions"]["head"]!=results["five"]["regions"]["head"]:
        raise ValueError("Foot changes reached head")
    for foot in ("foot0","foot1"):
        if results["whole"]["regions"][foot]!=results["three"]["regions"][foot]:
            raise ValueError("Changed the control feet")
    return results


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    if args.check:
        evidence=read(PIN)
        pin=evidence["review"]
        branch.verify(pin)
        if compare(pin)!=evidence["rows"]:
            raise ValueError("Different crop measurements")
    else:
        pin=generate()
        atomic(RUN/"margin-draft.json",encode(pin))
        atomic(RUN/PIN.name,encode(dict(schema=1,review=pin,rows=compare(pin))))
    print("http://127.0.0.1:5204/sculpt/?walk="+pin["report"]+"&run=three&before=1&versus=whole")
