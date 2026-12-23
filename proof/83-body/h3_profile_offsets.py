"""How repeatable is position compared with local shape? No surface enters this test."""
import argparse

import numpy as np
from scipy import ndimage

from h3_front_limits import start, read_front, directions, areas, read, HERE, atomic, front, encode
from h3_depth_reserve import registered
from h3_range_origin import origin

FILE = "profile-offsets.json"
PAIRS = (((0,2),(1,3)),((0,1),(2,3)),((0,3),(1,2)))


def tilt(error,calibration):
    """Learn a single plane in screen coordinates from interior blocks outside all crops."""
    if (error.ndim!=2 or calibration.shape!=error.shape or calibration.dtype!=bool or
            not np.isfinite(error[calibration]).all()):
        raise ValueError("Check offset error and calibration mask")
    y,x = np.nonzero(calibration)
    h,w = error.shape
    A = np.column_stack([(x+.5)/w-.5,(y+.5)/h-.5,np.ones(len(x))])
    b = error[calibration].astype(float)
    weight = np.ones(len(x))
    for _ in range(5):
        d,_,rank,_ = np.linalg.lstsq(A*weight[:,None],b*weight,rcond=None)
        if rank!=3:
            raise ValueError("Missing coverage for screen tilt")
        weight = (1.+(A@d-b)**2)**(-.25)
    y,x = np.ogrid[:h,:w]
    return d,d[0]*((x+.5)/w-.5)+d[1]*((y+.5)/h-.5)+d[2]


def compare():
    solver,pins,_,token,plan = start("feather")
    v = read_front(solver.spec).view
    fields = directions(solver,plan)
    windows = dict(areas(v.z.shape,fields))
    y,x = np.ogrid[:v.z.shape[0],:v.z.shape[1]]
    held = (x//96+y//96)%2==1
    inner = ndimage.distance_transform_edt(v.valid)>10.
    cal = inner&~held&~np.logical_or.reduce([windows[k] for k in fields])
    reference = read(HERE/"profile-reserve.json")["safespan"]
    result = {}
    for a,b in PAIRS:
        first,reg = registered(solver.data,a,solver,v.z.shape)
        second,other = registered(solver.data,b,solver,v.z.shape)
        error = (first.astype(float)-second)*1000.
        d,estimated = tilt(error,cal)
        record = {}
        for k,area in windows.items():
            train,test = area&inner&~held,area&inner&held
            row = origin(first,second,train,test)
            if k in fields and row["count"]!=reference["crop_"+k]["count"]:
                raise ValueError("Different reserved blocks")
            row["medianMm"] = round(float(np.median(error[test])),6)
            score = abs(error[test]-estimated[test])
            row["plane"] = dict(within=int((score<=1.).sum()),mm=np.percentile(score,[50,95]).round(6).tolist())
            record[k] = row
            print(k,a,row["shiftMm"],row["raw"]["within"],row["plane"]["within"],
                  row["relative"]["within"],row["count"],flush=True)
        result["".join(map(str,a))] = dict(first=reg,second=other,plane=d.round(6).tolist(),areas=record)
    return dict(photo=pins["image.png"],samples=token,shape=list(v.z.shape),
                calibration=int(cal.sum()),splits=result)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/FILE):
            raise ValueError("Different depth disagreement")
    else:
        atomic(front.DEST/FILE,encode(measured))
