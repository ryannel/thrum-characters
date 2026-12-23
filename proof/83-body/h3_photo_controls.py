"""What does an inferred contour correction do on established paired controls?"""
import argparse

import numpy as np

import h3_edge_response as e
import h3_photo_maps as photo
from depth.photo_fields import rims
from h3_photo_maps import mosaic as m, quantiles


def controls(kind="normal"):
    """Earlier pictures with the same prediction repeated after adding a test disk."""
    if kind not in ("normal","pointmap"):
        raise ValueError("Check control signal")
    def channel(v):
        if kind=="normal":
            return e.unit(v)
        return (v[:,:,2] if v.ndim==3 else v).astype(float)
    for key,folder,_ in e.controls():
        if key not in (*e.SOURCES,"even48"):
            continue
        crop = e.read(folder/"fields.json")["regions"]["_crop"]
        with np.load(folder/"fields.npz",allow_pickle=False) as data:
            base = channel(data[kind+"_crop"])
            h,w = base.shape[:2]
            cy = .53 if key in e.SOURCES else .48
            pos = (.5*w+.5*w/crop["input"][0]-.5,cy*h+.5*h/crop["input"][1]-.5,.05*w)
            labels = ("control",) if key in e.SOURCES else ("Hard","Quarter","Half")
            for tag in labels:
                name = key if key in e.SOURCES else "crop"+tag
                yield name,base,channel(data[kind+"_"+tag]),pos
    e.other.job.check(e.other.BANK)
    frame = e.other.directions if kind=="normal" else lambda key:channel(e.other.frame(key))
    base = frame("base")
    for tag in ("hard","fade"):
        yield "frame"+tag.title(),base,frame(tag),e.other.job.DISK


def compare():
    result = {}
    for key,clear,colour,pos in controls():
        cx,cy,r = pos
        left,top = np.rint([cx-1.6*r,cy-1.6*r]).astype(int)
        area = np.s_[top:top+int(3.2*r),left:left+int(3.2*r)]
        a,b = clear[area],colour[area]
        c = (cx-left,cy-top)
        t,_ = e.distance(a.shape[:2],(*c,r))
        whole = (t<1.46)&(t>0.)
        rim = abs(t-1)<.135
        radii = np.full(720,r)
        def angles(field):
            return {name:quantiles(m.angles(a[pts],field[pts])) for name,pts in
                    (("whole",whole),("rim",rim),("surround",whole&~rim))}
        record = {"original":angles(b)}
        for name,fn in [("narrow",rims.estimate),("broad",rims.broad)]:
            delta,info = fn(b,c,radii,guard=1.)
            check,placebo = fn(a,c,radii,guard=1.)
            record[name] = dict(angles(b+delta),change=info,placebo=placebo,clear=angles(a+check))
        result[key] = record
        print(key,*(record[k]["rim"][0] for k in ("original","narrow","broad")),
              "surround",*(record[k]["surround"][0] for k in ("original","narrow","broad")),
              "placebo",record["broad"]["placebo"]["changed"])
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = compare()
    path = "photo-controls.json"
    if args.check:
        if result!=photo.read(photo.HERE/path):
            raise ValueError("Check existing marked and unmarked controls")
    else:
        photo.write_report(photo.OUT/path,result)
