"""Falsification tests for the upper colour-edge inference. Never update the pair."""
import argparse

import cv2
import numpy as np
from scipy import ndimage

import h3_photo_maps as photo
from h3_photo_maps import OUT, HERE, sha, read, write_report
from h3_photo_checks import conditions, contrast
from h3_photo_validation import verified, camera, slopes
from h3_photo_replay import run
from h3_photo_viewer import build

PIN = "photo-edges.json"
TRIALS = ("context","drift","torso","balanced-rim","context-rim","balanced-broad","context-broad")
MENUS = {
    "context-study":("basic","balanced","context"),
    "rings-study":("balanced","context","balanced-rim","context-rim"),
    "wide-study":("balanced","balanced-rim","balanced-broad","context-broad"),
}
WIDTHS = (4,12,24)


def rebuild():
    run("controls","--check")
    run("context")
    run("directions")
    for args in ((),("--broad",)):
        for parent in ("balanced","context"):
            run("rim_field",parent,*args)
    run("checks",*TRIALS)


def sites(mark,origin,support,widths=WIDTHS):
    """Use one common set of complete eight-point transects across all scales."""
    if not widths or min(widths)<2 or mark.dtype!=bool or support.dtype!=bool:
        raise ValueError("Check edge widths and masks")
    cx,cy = origin
    pad = 4*max(widths)
    mark = np.pad(mark,pad)
    y,x = np.nonzero(mark&~ndimage.binary_erosion(mark))
    a,b = ndimage.center_of_mass(mark)
    radius = np.hypot(y-a,x-b)
    if not len(y) or np.any(radius<1):
        raise ValueError("Cannot determine edge directions")
    keep = np.ones(len(x),bool)
    points = {}
    for w in widths:
        t = (np.arange(8)-3.5)*w+.5
        i,j = (np.rint(p[:,None]+(p-z)[:,None]*t/radius[:,None]).astype(int) for p,z in ((y,a),(x,b)))
        ok = mark[i,j]
        keep &= ok[:,:4].all(1)&~ok[:,4:].any(1)
        u,v = j+cx-pad,i+cy-pad
        if min(u.min(),v.min(),support.shape[1]-u.max()-1,support.shape[0]-v.max()-1)<1:
            raise ValueError("Require exterior photo margin")
        keep &= support[v,u].all(1)
        points[str(w)] = u,v
    if not keep.any():
        raise ValueError("Missing complete colour crossings")
    return {k:(u[keep],v[keep]) for k,(u,v) in points.items()}


def describe(name):
    meta = read(OUT/name/"normal.json")
    check = read(OUT/name/"normal-checks.json")
    if (check["field"]!=meta["field"] or meta["image"]!=photo.PHOTO or meta["outline"]!=photo.TRACED or
            meta["png"]!=sha(OUT/name/"normal16.png") or meta["extended"]):
        raise ValueError("Check "+name)
    if "profiles" in meta:
        if meta["profiles"]["lower"]["changed"] or meta["changeMask"]!=sha(OUT/name/"normal-changes.png"):
            raise ValueError("Check inference footprint")
    result = {k:meta[k] for k in ("field","change","selection","profiles","changed","priorDeg","afterDeg") if k in meta}
    result.update(log=sha(OUT/name/"normal.json"),checks=sha(OUT/name/"normal-checks.json"),
                  held={n:[v["angle"][0],v["four"]["cos"]] for n,v in check["audit"].items()})
    return result


def compare():
    fields = {k:verified(k,"normal") for k in ("balanced",*TRIALS,"traced")}
    mask = photo.traced()&photo.checked_outline()
    valid = cv2.erode(mask.astype("uint8"),np.ones((3,3),"uint8"))!=0
    z = verified("adaptive","depth")
    lens = camera()
    scores = {}
    for side,origin,mark in conditions():
        records = {}
        for w,(x,y) in sites(mark,origin,valid).items():
            if not np.array_equal(fields["traced"][y,x],fields["balanced"][y,x]):
                raise ValueError("Original and current contour site differ")
            vectors,ok = slopes.directions(z,mask,x.ravel(),y.ravel(),lens)
            if not ok.all():
                raise ValueError("Unobserved depth derivative")
            compared = {k:contrast(field[y,x]) for k,field in fields.items() if k!="traced"}
            compared["slope"] = contrast(vectors.reshape(*x.shape,3))
            records[w] = compared
            print(side,w,"count",len(x),*(f"{k} {v['large']}" for k,v in compared.items()),flush=True)
        scores[side] = records
    return dict(schema=1,photo=photo.PHOTO,control=sha(HERE/"photo-controls.json"),
                normal=sha(OUT/"traced/normal.npy"),depth=sha(OUT/"adaptive/depth.npy"),
                crossings=scores,experiments={k:describe(k) for k in fields if k!="traced"},
                menus={key:build(methods,("normal",)) for key,methods in MENUS.items()})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rebuild",action="store_true")
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    if args.rebuild:
        rebuild()
    result = compare()
    if args.check:
        if result!=read(HERE/PIN):
            raise ValueError("Changed colour-edge hypotheses")
    else:
        write_report(OUT/PIN,result)
