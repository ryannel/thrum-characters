"""Separate normal selection from mesh density on the registered face."""
import argparse
from pathlib import Path
import numpy as np

from h3_front_observe import HERE, RUN, front, atomic, read, encode, digest, angle
from h3_review_detail import crop_camera, raster, face_geometry
from h3_front_transfer import range_field, full
import h3_front_branch as branch
import h3_occlusion_review as parent
import h3_front_detail as solver
import h3_transfer_audit as audit

PIN=HERE/"front-creases.json"
METHODS=dict(
    coarse=("Limit · 2×","Fit fine turns on the incoming grid. Allow up to 21° away from the original field.",2,21.),
    strict=("Reject · 4×","Double the face sampling along both axes. Discard large changes of direction as before.",4,None),
    bounded=("Limit · 4×","Use the denser surface and cap the local turn at 21°. Check each lid and both lip edges.",4,21.),
    direct=("Open · 4×","On the same grid, accept the entire crop turn at supported bends. Check the lip and nostril for large misses.",4,180.),
)


def solve(photo,item,factor,limit):
    row,mesh,support=branch.restore(item)
    if row["settings"]["method"]!="joint":
        raise ValueError("Check opening exposure")
    return solver.refine(photo.view,mesh,support,factor=factor,limit=limit,length=.004)


def generate():
    prior=branch.previous()
    photo=front()
    earlier=read(parent.PIN)["review"]
    proof=branch.read_build(branch.BANK,earlier["report"])["front"]
    methods={k:proof["methods"][k] for k in ("previous","joint")}
    cache=branch.Cache(branch.HOME,False)
    signature=dict(source=parent.source.base_code(),code=digest(Path(__file__)),fit=digest(Path(solver.__file__)))
    for k,(label,note,factor,limit) in METHODS.items():
        methods[k]=branch.derive(cache,photo,k,methods["joint"],signature,label,note,
            lambda p,item:solve(p,item,factor,limit))
    return branch.pack(prior,methods,"bounded")


def eyes(mesh,frame):
    """Fixed eye rectangles in the 768 × 1,024 head sensor, odd blocks only."""
    box,held,_,controls=audit.references("head")
    y,x=np.indices(held.shape)
    region=(y>355)&(y<454)&(((x>270)&(x<352))|((x>420)&(x<508)))
    ok=region&held
    camera=crop_camera(frame,full.SHAPE,box,held.shape)
    hit,_,_=raster(camera.project(mesh.xyz),mesh.faces,*held.shape[::-1])
    if not ok.any() or (hit[ok]<0).any():
        raise ValueError("Check eye sample")
    n=face_geometry(mesh.xyz,mesh.faces)[0][hit[ok]]
    out=dict(checked=int(ok.sum()))
    for k,(raw,aligned,_) in controls.items():
        def errors(a):
            err=angle(n,a[ok])
            return np.percentile(err,[50,90,99]).round(4).tolist()
        out[k]=dict(raw=errors(raw),aligned=errors(aligned))
    return out


def compare(pin):
    photo=front()
    study=branch.read_build(branch.BANK,pin["report"])["front"]
    rows={}
    match={}
    v=photo.view
    z4,_=range_field(v)
    for name in ("joint",*METHODS):
        item=study["methods"][name]
        row,mesh,support=branch.restore(item)
        group=METHODS[name][2] if name in METHODS else 2
        test=mesh.xyz[:,:2],mesh.faces,support
        prior=match.setdefault(group,test)
        if any(not np.array_equal(a,b) for a,b in zip(prior,test,strict=True)):
            raise ValueError("Unequal projected mesh or support")
        if np.count_nonzero(support[int(v.foreground.sum()):]):
            raise ValueError("Wrong support on interpolated heights")
        result=audit.evaluate(name,item,v,z4)
        scores=eyes(mesh,row["frames"][0])
        if rows and any(result["regions"][key]!=rows["joint"]["regions"][key]
                        for key in ("hand0","hand1","foot0","foot1")):
            raise ValueError("A face trial changed a limb")
        print(name,scores,flush=True)
        rows[name]=dict(result,eyes=scores)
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
            raise ValueError("Changed crease evidence")
    else:
        pin=generate()
        atomic(RUN/"crease-draft.json",encode(pin))
        atomic(RUN/PIN.name,encode(dict(schema=1,review=pin,rows=compare(pin))))
    print("http://127.0.0.1:5204/sculpt/?walk="+pin["report"]+"&run=bounded&before=1&versus=joint")
