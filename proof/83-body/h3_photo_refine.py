"""Re-read sensor cells only where their support changed on the photo.

Freeze every previously fitted camera, depth scale and low-frequency trend.
The untouched interior remains bit-identical. Both measured fields are
rebuilt independently on the newly supported pixels. Never paste edge RGB.
"""
import cv2
import numpy as np

import h3_photo_maps as photo
from h3_photo_maps import OUT, mosaic, fresh, standard, read, sha
import h3_photo_composite as direct
import h3_photo_normals as normals
import h3_photo_depth as depth
from h3_photo_validation import verified


def points(prior,current):
    changed = current^prior
    # Cover every bilinear footprint. The extra margin is for the depth
    # detector fit. This expands the work list only, never the outline.
    reach = cv2.dilate(changed.astype("uint8"),np.ones((41,41),np.uint8))>0
    return np.nonzero(reach&current)


def prepare(key,signal,prior,current,home):
    src = verified(key,signal)
    meta = read(OUT/key/(signal+".json"))
    if meta["extended"] or meta["bodyFallback"] or meta["outline"]!=photo.TRACED:
        raise ValueError("Check saved alignment")
    out = normals.blank(home,signal,current,channels=3 if signal=="normal" else 1)
    out[:] = src
    out[prior&~current] = 0.
    return src,meta,out


def contributing(spec,x,y):
    for name,row in sorted(spec["windows"].items()):
        if row["reserve"]:
            continue
        a,b,c,d = row["box"]
        use = (x>=a)&(x<c)&(y>=b)&(y<d)
        if use.any():
            yield name,row,use


def weight(x,y,row,mass):
    box = row["box"]
    px = (box[2]-box[0])/768.
    w = direct.priority(x,y,box)*mosaic.smoothstep(mass*3.)*(2./px)**2
    if row["level"]=="anchor":
        w *= 3.
    return w


def count_reuse(source,out,prior,current,y,x,old,used):
    both = prior[y,x]
    a,b = source[y[both],x[both]],out[y[both],x[both]]
    changed = np.any(a!=b,axis=1) if a.ndim==2 else a!=b
    return dict(parent=old["field"],prior=photo.TRACED,bodyFallback=0,
                restored=int((current&~prior).sum()),removed=int((prior&~current).sum()),
                reevaluated=len(x),modifiedInside=int(changed.sum()),contributors=used)


def directions(prior,current,home):
    src,old,out = prepare("balanced","normal",prior,current,home)
    y,x = points(prior,current)
    ref = standard(prior,"1024")
    spec,records = photo.measures("normal")
    count,top = np.zeros((2,len(x)),"f")
    total = np.zeros((len(x),3),"f")
    path = OUT/"balanced/normal-window.png"
    if sha(path)!=old["dominant"]:
        raise ValueError("Restore leading normal windows")
    index = cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    index[~current] = 0
    used = {}
    for key,row,take in contributing(spec,x,y):
        previous = direct.window(prior,key,row,spec,records)
        locked,meta = direct.register(prior,ref,key,previous,"balanced")
        if old["windows"][key]["observations"]!=meta:
            raise ValueError("Changed optical registration "+key)
        fields = direct.window(current,key,row,spec,records)
        pairs = [(f,r) for f,(_,r) in zip(fields,locked,strict=True)]
        u,v = x[take],y[take]
        n,mass = direct.observe(u,v,pairs)
        w = weight(u,v,row,mass)
        pick = w>top[take]
        top[take] = np.maximum(w,top[take])
        index[v[pick],u[pick]] = old["windows"][key]["index"]
        total[take] += n*w[:,None]
        count[take] += w
        used[key] = int((w>0).sum())
    if not np.all(count>1.e-6) or not np.array_equal(index>0,current):
        raise ValueError("Unobserved directions")
    out[y,x] = mosaic.unit(total/count[:,None])
    stats = count_reuse(src,out,prior,current,y,x,old,used)
    stats["dominant"] = photo.save(home/"normal-window.png",index)
    normals.export(home,current,out,np.zeros_like(current),stats)
    print("Normal",stats,flush=True)


def heights(prior,current,home):
    src,old,out = prepare("period","depth",prior,current,home)
    y,x = points(prior,current)
    ref = depth.foreground(prior)
    spec,records = photo.measures("pointmap")
    total,count = np.zeros((2,len(x)),"f")
    used = {}
    for key,row,take in contributing(spec,x,y):
        previous = fresh(prior,key,spec,records,"pointmap")
        locked,meta = depth.calibrate(ref,previous)
        if any(old["windows"][key][k]!=val for k,val in meta.items()):
            raise ValueError("Changed height calibration "+key)
        field = fresh(current,key,spec,records,"pointmap")
        field,carrier = depth.period.adjust(field)
        u,v = x[take],y[take]
        z,mass = depth.project(field,locked,u,v)
        w = weight(u,v,row,mass)
        total[take] += z*w
        count[take] += w
        used[key] = dict(pixels=int((w>0).sum()),carrier=carrier)
    if not np.all(count>1.e-6):
        raise ValueError("Unobserved heights")
    out[y,x] = total/count
    stats = count_reuse(src,out,prior,current,y,x,old,used)
    depth.export(home,current,out,np.zeros_like(current),stats)
    print("Depth",stats["field"],stats["modifiedInside"],flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    folder = OUT/"traced"
    folder.mkdir(exist_ok=True,parents=True)
    prior,current = photo.traced(),photo.checked_outline()
    directions(prior,current,folder)
    heights(prior,current,folder)
