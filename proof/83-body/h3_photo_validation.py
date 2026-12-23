"""Out-of-window depth checks and independent camera-space comparisons.

No result of these checks feeds either estimator. All test windows use the
same underlying image. Even blocks set units, odd blocks measure agreement.
"""
import argparse
import cv2
import numpy as np

import h3_photo_maps as photo
from h3_photo_maps import OUT, mosaic, quantiles
from h3_photo_checks import changes, controls, read_grid
from h3_photo_depth import foreground, calibrate
from h3_photo_viewer import camera
from depth.photo_fields import slopes


def depth_reference(ref,field):
    # Preserve the held window's periodic residual here. A detector correction
    # should never earn a better score merely for changing its own target.
    (a,b,delta),_ = calibrate(ref,field)
    l,t,r,d = field.box
    j,i = np.indices(field.support.shape)
    h,w = i.shape
    u,v = l+(i+.5)*(r-l)/w-.5,t+(j+.5)*(d-t)/h-.5
    measured = field.values.astype(float)*a+b+delta.read(u,v)
    keep = cv2.erode(field.mass,np.ones((25,25),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>.99
    test = keep&((i//32+j//32)%2==1)&(i%32>=6)&(i%32<26)&(j%32>=6)&(j%32<26)
    return measured,test


def assess(mask,values):
    reference = foreground(mask)
    result = {key:{} for key in values}
    for name,t in controls(mask,"pointmap"):
        z,core = depth_reference(reference,t)
        if core.sum()<128:
            raise ValueError("Check region support")
        for key,r in values.items():
            pred = read_grid(r,t,vec=False)
            result[key][name] = dict(count=int(core.sum()),mm=quantiles(1000.*abs(z[core]-pred[core])),
                                     four=changes(pred,z,core,2),twelve=changes(pred,z,core,6))
            stat = result[key][name]
            print(name,key,*stat["mm"][:2],stat["four"]["cos"],stat["four"]["ratio"],flush=True)
    return result


def distance(z,normal,mask,lens,x,y):
    angle,live = slopes.directions(z,mask,x,y,lens)
    a = mosaic.angles(normal[y[live],x[live]],angle[live])
    return dict(valid=len(a),unsupported=int((~live).sum()),degrees=quantiles(a),
                overTen=int(np.count_nonzero(a>10)),overThirty=int(np.count_nonzero(a>30)))


def concordance(mask,normal,values):
    # Every ray within 25 photo pixels of the boundary, plus an unbiased
    # complete grid in the interior. No stride aligned to a decoder period.
    result = {key:{} for key in values}
    core = cv2.erode(mask.astype("uint8"),np.ones((51,51),"uint8"),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    lens = camera()
    for name,box in [("interior",photo.FRAME),("outline",photo.FRAME)]+[
            (k,r["box"]) for k,r in sorted(photo.plan()["windows"].items()) if r["level"] in ("fine","anchor")]:
        a,b,c,d = box
        if name=="outline":
            y,x = np.nonzero(mask&~core)
        else:
            stride = 7 if name=="interior" else 1
            j,i = np.nonzero(core[b:d:stride,a:c:stride])
            y,x = j*stride+b,i*stride+a
        for key,z in values.items():
            result[key][name] = distance(z,normal,mask,lens,x,y)
        print(name,*[(k,*v[name]["degrees"][:2]) for k,v in result.items()],flush=True)
    return result


def verified(key,signal):
    p = OUT/key/(signal+".npy")
    if photo.sha(p)!=photo.read(p.with_suffix(".json"))["field"]:
        raise ValueError("Rebuild "+str(p))
    return np.load(p,mmap_mode="r")


def compare(methods,normal):
    mask = photo.checked_outline() if normal=="traced" else photo.traced()
    values = {k:verified(k,"depth") for k in methods}
    scores = assess(mask,values)
    checks = concordance(mask,verified(normal,"normal"),values)
    for k in methods:
        photo.write_report(OUT/k/"depth-checks.json",dict(field=photo.sha(OUT/k/"depth.npy"),
            directions=photo.sha(OUT/normal/"normal.npy"),audit=scores[k],angles=checks[k]))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("methods",nargs="+")
    cli.add_argument("--normal",default="balanced")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    compare(args.methods,args.normal)
