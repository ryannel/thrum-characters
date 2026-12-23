"""Audit the measured period on repeated depth reads. No normal targets."""
import argparse
import cv2
import numpy as np

import h3_photo_maps as photo
from h3_front_signal import energy
from depth.photo_fields import period


def segment(home,name):
    with np.load(home/(name+".npz"),allow_pickle=False) as data:
        return data["field"]


def describe(z,mask):
    use = period.common(mask)
    q = np.abs(period.mixed(z.astype(float)))[use]
    rms = np.sqrt(np.square(np.minimum(q,np.percentile(q,95))).mean())
    return dict(power=energy(z,mask),clippedMixedRms=round(float(rms),12))


def pulses(z,raw,mask,pitch=8,*,adaptive=False):
    # Authorise only the strong measured carrier, not any high-frequency field.
    interior = cv2.erode(mask.astype("uint8"),np.ones((29,29),"uint8"),
                         borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    before = describe(raw,interior)
    if before["power"]<.60:
        raise ValueError("Check that this decoder actually has the four-pixel diagonal")
    delta = period.fit(z,raw,mask,pitch=pitch,adaptive=adaptive)
    return z-delta,dict(raw=before,combined=describe(z,interior),corrected=describe(z-delta,interior),
                        pitch=pitch,grid=list(z.shape[::-1]),sites=int(interior.sum()))


def adjust(field,*,adaptive=False):
    raw = segment(photo.DEST/"pointmap",field.name)
    z,info = pulses(field.values,raw[0],field.support,adaptive=adaptive)
    if adaptive:
        info["adaptive"] = True
    fitted = photo.mosaic.Field(field.name,field.box,z,field.support)
    return fitted,info


def deviation(pred,held,mask):
    slopes = []
    for axis in (0,1):
        err = pred.astype(float)-held
        slopes.append((np.roll(err,1,axis)-np.roll(err,-1,axis))[mask]*.5)
    delta = np.hypot(*slopes)
    return np.percentile(delta,[50,95,99]).round(12).tolist()


def validate():
    spec,records = photo.measures("pointmap")
    mask = photo.traced()
    result = {}
    for name in sorted(photo.NAMES):
        field = photo.fresh(mask,name,spec,records,"pointmap")
        raw = segment(photo.DEST/"pointmap",name)
        moves = records[name]["offsets"]
        if len(raw)!=16 or any(y for x,y in moves[:4]) or not all(y for x,y in moves[4:]):
            raise ValueError("Require disjoint horizontal and vertical repeats")
        first,_ = photo.mosaic.unshift(raw[:4],moves[:4])
        unseen,_ = photo.mosaic.unshift(raw[4:],moves[4:])
        core = cv2.erode(field.mass,np.ones((29,29),"uint8"),borderType=cv2.BORDER_CONSTANT,borderValue=0)>.99
        row = dict(first=deviation(first,unseen,core),count=int(core.sum()),pitch={})
        for pitch in (8,12,16,24,32):
            fitted = first-period.fit(first,raw[0],field.support,pitch=pitch)
            row["pitch"][str(pitch)] = deviation(fitted,unseen,core)
        result[name] = row
        print(name,np.round(np.array([row["first"],row["pitch"]["8"]])*1.e6,3))
    return dict(samples=photo.sha(photo.DEST/"pointmap/measurements.json"),windows=result)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    result = validate()
    path = "photo-period.json"
    if args.check:
        if result!=photo.read(photo.HERE/"photo-composites.json")["period"]:
            raise ValueError("Changed depth repeat error")
    else:
        photo.write_report(photo.OUT/path,result)
