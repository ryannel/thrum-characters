"""An alternative torso observation selected on the two upper colour edges.

Select one complete window with both marks safely inside. Test the surrounding
relief on a wider unused framing. Keep the two measurements separate.
"""
import cv2
import numpy as np

import h3_photo_maps as photo
from h3_photo_maps import OUT, mosaic, fresh, batches, quantiles
from h3_photo_normals import fit, blank, export
from h3_photo_checks import conditions, sample, contrast


def compare_rims(mask,spec,records):
    probes = []
    for side,(a,b),mark in conditions():
        if side=="lower":
            continue
        i,j,_,_,_ = sample(mark,1.,mask[b:b+len(mark),a:a+mark.shape[1]],(0,0))
        probes.append((i+b,j+a))
    if len(probes)!=2:
        raise ValueError("Check upper colour marks")
    points = np.vstack([np.column_stack((x.ravel(),y.ravel())) for y,x in probes])
    lo = points.min(0)
    hi = points.max(0)
    eligible = {}
    for key in sorted(records):
        row = spec["windows"][key.removesuffix("_flip")]
        if row["reserve"]:
            continue
        l,t,r,b = row["box"]
        space = min(lo[0]-l,lo[1]-t,r-hi[0],b-hi[1])/(r-l)
        if space<.09:
            continue
        field = fresh(mask,key,spec,records)
        counts = []
        for v,u in probes:
            vec,mass = field.read(u,v)
            if np.min(mass)<.99:
                raise ValueError("Incomplete rim support")
            counts.append(contrast(vec))
        eligible[key] = dict(traces=counts,clearance=round(float(space),6),
                             alerts=sum(q["large"] for q in counts))
    if len(eligible)<2:
        raise ValueError("Need several complete independent framings")
    return min(eligible,key=lambda k:eligible[k]["alerts"]),eligible


def window_weight(x,y,box):
    a,b,c,d = box
    gap = np.minimum(np.minimum(x-a+.5,c-x-.5),np.minimum(y-b+.5,d-y-.5))/(c-a)
    return mosaic.smoothstep((gap-.015)/.08).astype("f")*mosaic.smoothstep(((d-y-.5)/(d-b)-.21)/.25)


def compose():
    mask = photo.traced()
    current = OUT/"balanced"
    report = photo.read(current/"normal.json")
    if report["outline"]!=photo.TRACED or report["field"]!=photo.sha(current/"normal.npy"):
        raise ValueError("Restore the fitted close-ups")
    spec,records = photo.measures("normal")
    key,scores = compare_rims(mask,spec,records)
    print("Selected",key,{k:s["alerts"] for k,s in scores.items()},flush=True)
    anchor = fresh(mask,key,spec,records)
    r,notes = fit(photo.standard(mask,"1024"),anchor)
    home = OUT/"context"
    home.mkdir(exist_ok=True,parents=True)
    old = np.load(current/"normal.npy",mmap_mode="r")
    new = blank(home,"normal",mask)
    new[:] = old
    influence = np.zeros(mask.shape,"uint8")
    angles = []
    for x,y in batches(mask,anchor.box):
        q,mass = anchor.read(x,y)
        w = window_weight(x,y,anchor.box)*mosaic.smoothstep(mass*3.)
        a = w>0
        n = mosaic.unit((1-w[:,None])*old[y,x]+w[:,None]*(q@r.T))
        new[y[a],x[a]] = n[a]
        influence[y[a],x[a]] = np.maximum(1,np.rint(255*w[a])).astype("uint8")
        angles.append(mosaic.angles(old[y[a],x[a]],n[a]))
    stats = dict(parent=report["field"],selection=key,candidates=scores,window=notes,
                 changeDeg=quantiles(np.concatenate(angles)),count=int(np.count_nonzero(influence)),
                 weights=photo.save(home/"normal-source.png",influence))
    if report["extended"]:
        raise ValueError("Resolve extrapolations before mixing fields")
    export(home,mask,new,np.zeros_like(mask),stats)
    print(stats["changeDeg"],stats["field"])


if __name__=="__main__":
    cv2.setNumThreads(1)
    compose()
