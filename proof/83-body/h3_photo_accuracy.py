"""Disjoint depth repeats, all-ray audit and perimeter proof."""
import argparse
import cv2
import numpy as np
from h3_photo_maps import OUT, HERE, SIZE, PHOTO, PERIMETER, read, sha, write_report, batches, checked_outline, traced
from h3_photo_period import segment, deviation, energy, period, photo
from h3_photo_validation import verified, camera, slopes, mosaic
from h3_photo_viewer import build

PIN = "photo-perimeter.json"


def repeat_check(mask):
    spec,records = photo.measures("pointmap")
    out = {}
    for name in sorted(photo.NAMES):
        field = photo.fresh(mask,name,spec,records,"pointmap")
        raw = segment(photo.DEST/"pointmap",name)
        moves = records[name]["offsets"]
        if len(raw)!=16 or any(y for x,y in moves[:4]) or not all(y for x,y in moves[4:]):
            raise ValueError("Check shift order")
        ref,_ = mosaic.unshift(raw[:4],moves[:4])
        target,_ = mosaic.unshift(raw[4:],moves[4:])
        def inner(k):
            return cv2.erode(field.mass,np.ones((k,k),"uint8"),borderType=cv2.BORDER_CONSTANT,borderValue=0)>.99
        core = inner(29)
        edge = inner(3)&~core
        row = dict(interior=int(core.sum()),boundary=int(edge.sum()))
        for key in ("combined","fixed","adaptive"):
            r = ref if key=="combined" else ref-period.fit(ref,raw[0],field.support,pitch=8,adaptive=key=="adaptive")
            row[key] = dict(inner=deviation(r,target,core),edge=deviation(r,target,edge),
                            interiorPower=energy(r,core),edgePower=energy(r,edge))
        out[name] = row
        print(name,*[(k,round(row[k]["edge"][1]*1.e6,3)) for k in ("combined","fixed","adaptive")],flush=True)
    return out


def statistics(x):
    return dict(count=len(x),degrees=photo.quantiles(x),above10=int((x>10).sum()),above25=int((x>25).sum()))


def all_rays(normal,z,mask):
    """Check all eligible photo rays, including every narrow extremity."""
    c = camera()
    diff = np.full(mask.shape,-1.,"f")
    for x,y in batches(mask):
        vec,ok = slopes.directions(z,mask,x,y,c)
        diff[y[ok],x[ok]] = mosaic.angles(normal[y[ok],x[ok]],vec[ok])
    valid = diff>=0
    inner = cv2.erode(mask.astype("uint8"),np.ones((51,51),"uint8"),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    measurements = dict(all=statistics(diff[valid]),interior=statistics(diff[valid&inner]),
                        border=statistics(diff[valid&~inner]),unsupported=int((mask&~valid).sum()))
    for name,row in photo.plan()["windows"].items():
        if row["level"] not in ("anchor","fine"):
            continue
        a,b,r,d = row["box"]
        region = diff[b:d,a:r]
        measurements[name] = statistics(region[region>=0])
    return measurements


def validate():
    base,mask = traced(),checked_outline()
    r = read(OUT/"perimeter/outline.json")
    if (r["outline"]!=PERIMETER or not np.array_equal(mask&~base,cv2.imread(str(OUT/"perimeter/added.png"),0)>0)
            or not np.array_equal(base&~mask,cv2.imread(str(OUT/"perimeter/removed.png"),0)>0)):
        raise ValueError("Check colour-supported changes")
    guard = cv2.dilate((mask^base).astype("uint8"),np.ones((41,41),np.uint8))==0
    for signal,k in (("normal","balanced"),("depth","period")):
        old = verified(k,signal)
        new = verified("traced",signal)
        for start in range(0,len(base),128):
            a = slice(start,start+128)
            ok = guard[a]
            if not np.array_equal(new[a][ok],old[a][ok]):
                raise ValueError("Contour changed the unaffected interior")
    n = verified("traced","normal")
    evidence = dict(schema=1,photo=PHOTO,grid=list(SIZE),outline=r,normal=sha(OUT/"traced/normal.json"),
                    repeats=repeat_check(mask),depth={})
    direct = read(OUT/"period/depth.json")
    for k in ("traced","adaptive"):
        depth = verified(k,"depth")
        data = read(OUT/k/"depth.json")
        if data["outline"]!=PERIMETER or data["bodyFallback"] or data["extended"]:
            raise ValueError("Unexpected extrapolation")
        if k=="adaptive":
            for key,window in data["windows"].items():
                if any(window[j]!=direct["windows"][key][j] for j in ("fit","correction","box")):
                    raise ValueError("Changed optical scale or broad shape")
        angles = all_rays(n,depth,mask)
        print(k,angles["interior"],angles["border"],flush=True)
        checks = read(OUT/k/"depth-checks.json")
        if checks["field"]!=data["field"] or checks["directions"]!=sha(OUT/"traced/normal.npy"):
            raise ValueError("Wrong validation inputs")
        evidence["depth"][k] = dict(record=sha(OUT/k/"depth.json"),angles=angles,held=checks["audit"])
    return evidence


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    result = validate()
    result["contourMenu"] = build(("period","traced"),("normal","depth"))
    result["depthMenu"] = build(("traced","adaptive"),("normal","depth"))
    if args.check:
        if result!=read(HERE/PIN):
            raise ValueError("Perimeter, predictions or their checks have changed")
    else:
        write_report(OUT/PIN,result)
