"""Does a sharp step at the finger overlap recur in both original crops?"""
import argparse
import cv2
import numpy as np
from h3_photo_maps import HERE, checked_outline, traced, measures, fresh, read
from h3_photo_depth import foreground, calibrate, period, project
from h3_photo_validation import verified


def samples(patches,depth,mask):
    # Image-right fingers, immediately above the opening. The window follows
    # the visible oblique fold in RGB. No sample reaches over the backdrop.
    # At row 3461 both sensor footprints already include the backdrop.
    y = np.arange(3430,3461)
    x = 5240+np.trunc((y-3460)*1.25).astype(int)
    i = x[:,None]+np.arange(-15,16)
    j = np.broadcast_to(y[:,None],i.shape)
    if not mask[j,i].all():
        raise ValueError("Check finger opening")
    record = {}
    locations = []
    for key in ("hand1","digits1","adaptive"):
        if key=="adaptive":
            v = depth[j,i]
        else:
            field,calibration = patches[key]
            v,w = project(field,calibration,i,j)
            if w.min()<.999:
                raise ValueError("Missing neighbour on measured finger")
        mm = v.astype(float)*1000.
        slope = np.diff(mm,axis=1)
        steps = np.argmax(abs(slope),axis=1)
        t = np.arange(len(steps))
        hits = i[t,steps]
        locations.append(hits)
        jumps = slope[t,steps]
        target = int(np.flatnonzero(y==3460)[0])
        record[key] = dict(sample=dict(x=int(hits[target]),y=int(y[target]),nextX=int(hits[target]+1),
                                      stepMm=round(float(jumps[target]),5)),
                           negative=int((jumps<0).sum()),medianStepMm=round(float(np.median(jumps)),5))
    delta = abs(locations[0]-locations[1])
    return dict(lines=len(y),coincident=int((delta==0).sum()),withinOne=int((delta<=1).sum()),rows=record)


def audit():
    prior,mask = traced(),checked_outline()
    ref = foreground(prior)
    spec,records = measures("pointmap")
    patches = {}
    for key in ("hand1","digits1"):
        cal,_ = calibrate(ref,fresh(prior,key,spec,records,"pointmap"))
        field,_ = period.adjust(fresh(mask,key,spec,records,"pointmap"),adaptive=True)
        patches[key] = field,cal
    return samples(patches,verified("adaptive","depth"),mask)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    report = audit()
    if args.check:
        if report!=read(HERE/"photo-front.json")["finger"]:
            raise ValueError("Changed finger contact readings")
    print(report)
