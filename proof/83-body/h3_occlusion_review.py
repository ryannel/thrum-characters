"""Matched local solves at a suspected occlusion, with and without a cut."""
import argparse
from pathlib import Path
import numpy as np

from h3_front_observe import HERE, RUN, front, atomic, read, encode, digest
import h3_front_branch as branch
import h3_front_occlusion as fold
import h3_front_transfer as transfer
import h3_margin_review as source

PIN=HERE/"front-banks.json"
METHODS=dict(
    joined=("Joined","Re-fit both arm junctions with the original connectivity. A continuous front joins overlapping surfaces."),
    separate=("Separate","Allow a depth step on each detected overlap. Rotate to see the open edges. Compare against original depth."),
    joint=("Depth + turn","Follow the depth step and normal turn together. Inspect the top of the overlap, then rotate."),
)


def derive(photo,item,method):
    row,mesh,support=branch.restore(item)
    if row["settings"]["method"]!="three":
        raise ValueError("Check prior trial")
    z4,n=transfer.range_field(photo.view)
    cut,joint=method!="joined",method=="joint"
    trial,support,target,tracks=fold.occlude(photo.view,mesh,support,z4,n,cut=cut,joint=joint)
    return trial,support,target,dict(cut=cut,joint=joint,tracks=tracks)


def generate():
    prior=branch.previous()
    photo=front()
    earlier=read(source.PIN)["review"]
    proof=branch.read_build(branch.BANK,earlier["report"])["front"]
    methods={k:proof["methods"][k] for k in ("previous","three")}
    cache=branch.Cache(branch.HOME,False)
    signature=dict(source=source.base_code(),code=digest(Path(__file__)),fit=digest(Path(fold.__file__)))
    for k,(label,note) in METHODS.items():
        methods[k]=branch.derive(cache,photo,k,methods["three"],signature,label,note,
            lambda p,item:derive(p,item,k))
    return branch.pack(prior,methods,"joint")


def compare(pin):
    photo=front()
    study=branch.read_build(branch.BANK,pin["report"])["front"]
    v=photo.view
    z4,n=transfer.range_field(v)
    tracks=fold.tracks(v,z4,n)
    rows={}
    projected=None
    for name in ("three",*METHODS):
        row,mesh,support=branch.restore(study["methods"][name])
        k=int(v.foreground.sum())
        if np.count_nonzero(support[k:]):
            raise ValueError("Unwarranted support on rim")
        if name in METHODS:
            measured=row["diagnostic"]["detail"]["tracks"]
            expected=[fold.joint_trace(t,n,z4) for t in tracks] if name=="joint" else tracks
            if len(measured)!=len(expected) or any(t.curve.round(4).tolist()!=r["x"] for t,r in zip(expected,measured,strict=True)):
                raise ValueError("Different crossing")
        # The visibility cut must not remove or add a single native hit.
        cam=v.camera.resample(8448/v.z.shape[0])
        from raster import raster
        mask=raster(cam.project(mesh.xyz),mesh.faces,5632,8448)[0]>=0
        if projected is None:
            projected=mask
        if not np.array_equal(mask,projected):
            raise ValueError("Native silhouette changed")
        rows[name]=dict(source=study["methods"][name]["build"],bends=row["stats"]["bends"],
                        nativeCovered=int(mask.sum()),charts=row["diagnostic"]["chart"])
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    if args.check:
        evidence=read(PIN)
        pin=evidence["review"]
        branch.verify(pin)
        if compare(pin)!=evidence["rows"]:
            raise ValueError("Changed occlusion evidence")
    else:
        pin=generate()
        atomic(RUN/"bank-draft.json",encode(pin))
        atomic(RUN/PIN.name,encode(dict(schema=1,review=pin,rows=compare(pin))))
    print("http://127.0.0.1:5204/sculpt/?walk="+pin["report"]+"&run=joint&before=1&versus=three")
