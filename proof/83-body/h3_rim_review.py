"""Compare colour crossings and slope-constrained crossings on the same hollow."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from h3_front_observe import HERE, RUN, front, atomic, read, encode, digest
import h3_front_branch as branch
import h3_photo_rim as contour
from h3_native_windows import BOXES
from h3_transfer_review import code as base_code
from raster import raster

PIN=HERE/"front-outline.json"
METHODS=dict(
    trace=("Photo edge","Follow the native colour threshold along crossing edges. Check new folds on the rim."),
    rim=("Fitted edge","Trace the same native edge and fit the fringe slopes. All registered heights are fixed.")
)


def coverage(view,model,rgb):
    """Fixed test band about the old mask. A same-image fit check only."""
    shape=rgb.shape[:2]
    h,w=view.foreground.shape
    if w*shape[0]!=h*shape[1]:
        raise ValueError("Incompatible colour image")
    cam=view.camera.resample(shape[0]/h)
    proj=raster(cam.project(model.xyz),model.faces,*shape[::-1])[0]>=0
    fg=cv2.resize(view.foreground.astype("uint8"),shape[::-1],interpolation=cv2.INTER_NEAREST_EXACT)
    kernel=np.ones((9,9),np.uint8)
    band=cv2.dilate(fg,kernel)!=cv2.erode(fg,kernel)
    target=contour.evidence(rgb[band])>=0
    missing=np.zeros(shape,bool)
    outside=np.zeros(shape,bool)
    missing[band]=target&~proj[band]
    outside[band]=~target&proj[band]
    def counts(a,b,c,d):
        mask=np.s_[b:d,a:c]
        return dict(total=int(band[mask].sum()),missing=int(missing[mask].sum()),
                    outside=int(outside[mask].sum()))
    return dict(total=counts(0,0,*shape[::-1]),windows={k:counts(*box) for k,box in BOXES.items()})


def solve(photo,item,fit):
    row,mesh,support=branch.restore(item)
    v=photo.view
    heights=v.render(mesh.xyz,mesh.faces)[2]
    result,detail=contour.trace(v,mesh,contour.source(),fit=fit)
    if row["diagnostic"]["chart"]!=branch.check_projection(v,result,heights):
        raise ValueError("A registered height moved")
    return result,support,heights,detail


def measure(study):
    result={}
    selected=study["front"]["methods"]
    v=front().view
    for name in ("select","trace","rim"):
        row,mesh,_=branch.restore(selected[name])
        scores=coverage(v,mesh,contour.source())
        result[name]=dict(source=selected[name]["build"],chart=row["diagnostic"]["chart"],
                          bends=row["stats"]["bends"],coverage=scores)
        print(name,scores["total"],flush=True)
    if (result["trace"]["coverage"]!=result["rim"]["coverage"] or
            any(r["chart"]!=result["select"]["chart"] for r in result.values())):
        raise ValueError("Different colour test or changed registered rays")
    return result


def generate():
    prior=branch.previous()
    photo=front()
    old=prior["front"]["methods"]
    methods={k:old[k] for k in ("previous","frame","windows","select")}
    cache=branch.Cache(branch.HOME,False)
    signature=dict(original=base_code(),code=digest(Path(__file__)),
                   contour=digest(Path(contour.__file__)),rgb=digest(contour.SOURCE))
    for k,(label,note) in METHODS.items():
        methods[k]=branch.derive(cache,photo,k,old["select"],signature,label,note,
            lambda p,item:solve(p,item,fit=k=="rim"))
    return branch.pack(prior,methods,"rim")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    if args.check:
        evidence=read(PIN)
        pin=evidence["review"]
        branch.verify(pin)
        audit=measure(branch.read_build(branch.BANK,pin["report"]))
        if audit!=evidence["rows"]:
            raise ValueError("Changed native mask measurements")
    else:
        pin=generate()
        audit=measure(branch.read_build(branch.BANK,pin["report"]))
        atomic(RUN/PIN.name,encode(dict(schema=1,review=pin,rows=audit)))
    print("http://127.0.0.1:5204/sculpt/?walk="+pin["report"]+"&run=rim&before=1&versus=select")
