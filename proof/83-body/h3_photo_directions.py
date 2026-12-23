"""Evaluate the effect of broad camera drift on the joined directions."""
import cv2
import numpy as np

import h3_photo_maps as photo
from h3_photo_maps import OUT, batches, quantiles, mosaic, standard
from h3_photo_normals import blank, export
from depth.photo_fields import trend


def correct(home,reference):
    mask = photo.traced()
    parent = OUT/reference
    original = np.load(parent/"normal.npy",mmap_mode="r")
    info = photo.read(parent/"normal.json")
    if info["field"]!=photo.sha(parent/"normal.npy") or info["extended"] or info["outline"]!=photo.TRACED:
        raise ValueError("Check input observations")
    base = standard(mask,"1024")
    core = cv2.erode(base.mass,np.ones((7,7),"uint8"))>.99
    y,x = np.nonzero(core)
    w,h = base.mass.shape[::-1]
    u = (x+.5)*photo.SIZE[0]/w-.5
    v = (y+.5)*photo.SIZE[1]/h-.5
    close = original[np.rint(v).astype(int),np.rint(u).astype(int)]
    main = base.values[y,x]
    live = (main[:,2]>.2)&(close[:,2]>.2)
    fit = live&((x//12+y//12)%2==0)
    err = np.cross(close,main)
    tilt = trend.fit(u[fit],v[fit],err[fit],photo.FRAME,216.,penalty=.014,knee=.024)
    home.mkdir(exist_ok=True,parents=True)
    corrected = blank(home,"normal",mask)
    amounts = []
    for x,y in batches(mask):
        rot = tilt.read(x,y)
        length = np.linalg.norm(rot,axis=1)
        rot *= np.minimum(.85,.08/np.maximum(length,1.e-6))[:,None]
        inp = original[y,x]
        corrected[y,x] = mosaic.unit(inp+np.cross(rot,inp))
        amounts.append(mosaic.angles(corrected[y,x],inp))
    check = live & ~fit
    sample = corrected[np.rint(v).astype(int),np.rint(u).astype(int)]
    stats = dict(parent=info["field"],prior=reference,trend=tilt.record(),change=quantiles(np.concatenate(amounts)),
                 priorDeg=quantiles(mosaic.angles(close[check],main[check])),
                 afterDeg=quantiles(mosaic.angles(sample[check],main[check])))
    export(home,mask,corrected,np.zeros_like(mask),stats)
    print(stats["priorDeg"],stats["afterDeg"],stats["change"])


if __name__=="__main__":
    cv2.setNumThreads(1)
    correct(OUT/"drift","balanced")
    correct(OUT/"torso","context")
