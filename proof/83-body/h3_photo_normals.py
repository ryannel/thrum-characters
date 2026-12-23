"""Join camera-space direction fields on the photo lattice. Never read a height."""
import argparse
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import h3_photo_maps as photo
from h3_photo_maps import FRAME, NAMES, OUT, batches, quantiles, mosaic, standard, fresh


def fit(reference,local):
    """Align the optical directions. The original pixel rays never slide."""
    x,y,a,b = local.box
    w,h = local.values.shape[1::-1]
    core = cv2.erode(local.support.astype("uint8"),np.ones((17,17),np.uint8)).astype(bool)
    j,i = np.nonzero(core)
    use = ((j//96+i//96)%2==0)&(j%3==0)&(i%3==0)
    j,i = j[use],i[use]
    u,v = x+(i+.5)*(a-x)/w-.5,y+(j+.5)*(b-y)/h-.5
    main,mass = reference.read(u,v)
    close = local.values[j,i]
    valid = (main[:,2]>.18)&(close[:,2]>.18)&(mass>.98)
    main,close = main[valid],close[valid]
    r = mosaic.rotation(main,close)
    error = mosaic.angles(main,close@r.T)
    return r.astype("f"),dict(box=list(local.box),samples=len(close),
        rotationDeg=Rotation.from_matrix(r).as_rotvec(degrees=True).round(6).tolist(),
        rawDeg=quantiles(mosaic.angles(main,close)),alignedDeg=quantiles(error))


def blank(home,key,mask,channels=3):
    return np.lib.format.open_memmap(home/(key+".npy"),mode="w+",dtype="f",
                                     shape=(*mask.shape,channels) if channels>1 else mask.shape)


def foundation(mask,source,out):
    restored = np.zeros(mask.shape,bool)
    for x,y in batches(mask):
        vec,mass = source.read(x,y)
        out[y,x] = vec
        restored[y,x] = mass<1.e-6
    return restored


def taper(x,y,box):
    a,b,c,d = box
    gap = np.minimum(np.minimum(x-a+.5,c-x-.5),np.minimum(y-b+.5,d-y-.5))
    return mosaic.smoothstep((gap/(c-a)-.025)/.12).astype("f")


def layer(mask,out,restored,source,rotation):
    """Blend a single prediction through its edge. No filtering of the pixels."""
    used = extended = 0
    for x,y in batches(mask,source.box):
        vec,mass = source.read(x,y)
        w = taper(x,y,source.box)
        w *= mosaic.smoothstep(mass*3.)
        used += int((w>0).sum())
        extended += int((mass==0).sum())
        current = out[y,x]
        out[y,x] = mosaic.unit(current+w[:,None]*(vec@rotation.T-current))
        restored[y,x] &= w<1.
    return dict(contributing=used,zeroMass=extended)


def base_map(mask,home,*,full=False):
    base = standard(mask,"1024")
    out = blank(home,"normal",mask)
    missing = foundation(mask,base,out)
    stats = dict(bodyExtended=int(missing.sum()),windows={})
    if not full:
        for name in ("torso",*NAMES):
            field = standard(mask,name)
            r,info = fit(base,field)
            stats["windows"][name] = dict(info,**layer(mask,out,missing,field,r))
    return out,missing,stats


def export(home,mask,out,missing,stats):
    stats["image"] = photo.PHOTO
    stats["outline"] = photo.MASK if np.array_equal(mask,photo.source()) else photo.TRACED
    stats["samples"] = photo.SAMPLES
    stats["grid"] = list(photo.SIZE)
    stats["visible"] = int(mask.sum())
    stats["extended"] = int(missing.sum())
    stats["noDirect"] = photo.save(home/"normal-extended.png",missing.astype("uint8")*255)
    stats.update(photo.normal_files(home,mask,out))
    out.flush()
    stats["field"] = photo.sha(home/"normal.npy")
    photo.write_report(home/"normal.json",stats)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("method",choices=("body","basic"))
    args = cli.parse_args()
    start = time.monotonic()
    cv2.setNumThreads(1)
    mask = photo.source()
    home = OUT/args.method
    home.mkdir(exist_ok=True,parents=True)
    result = base_map(mask,home,full=args.method=="body")
    print("Accumulated",round(time.monotonic()-start,1),flush=True)
    export(home,mask,*result)
    print("Saved",home,result[-1]["field"],result[-1]["extended"],round(time.monotonic()-start,1))


if __name__=="__main__":
    main()
