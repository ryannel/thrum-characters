"""Find the closest projection of the fitted form without using the requested angles.

Normalized outline overlap drives search. The blue marks can resolve the
near symmetry between front and back without changing any source pixels.
"""
from functools import lru_cache
import cv2
import numpy as np
from form_review import ROOT, base, SCALE, FLOOR, orbit, material, raster, iou, bank,h3
from h3_metrics import masks

W,H=184,224
SPAN=210


@lru_cache(maxsize=1)
def model():
    data=bank.read(h3.HERE/"form-summary.json")["inputs"]
    if h3.digest(ROOT/"cage.npz") != data["cage"]:
        raise ValueError("Restore the fitted mannequin for the camera check")
    with np.load(ROOT/"cage.npz",allow_pickle=False) as archive:
        v=archive["reference"]*[SCALE,-SCALE,SCALE]+[0,FLOOR*SCALE,0]
        faces=base.triangles(archive["faces"])
    paint=material(v[faces].mean(axis=1),"labels")
    return v,faces,paint


@lru_cache(maxsize=1250)
def project(yaw,pitch):
    v,faces,paint=model()
    rotated=v@orbit(yaw,pitch).T
    xy=rotated[:,:2]
    xy-=(xy.min(0)+xy.max(0))*.5
    scale=SPAN/np.ptp(xy[:,1])
    xy*=np.array([scale,-scale])
    xy+=[W/2,H/2]
    hit,_,_=raster(rotated,faces,W,H)
    fg=hit>=0
    return fg,paint[hit]&fg


def normalise(fg,blue):
    x,y,w,h=cv2.boundingRect(fg.astype("uint8"))
    scale=SPAN/h
    transform=np.array([[scale,0,W/2-scale*(x+(w-1)/2)],[0,scale,H/2-scale*(y+(h-1)/2)]])
    def resample(arr):
        return cv2.warpAffine(arr.astype("uint8"),transform,(W,H),flags=cv2.INTER_NEAREST)>0
    return resample(fg),resample(blue)


def search(rgb):
    target,paint=normalise(*masks(rgb))
    seen={}
    def measure(yaw,tilt):
        key=((yaw+180)%360-180,tilt)
        if key in seen or abs(tilt)>60:
            return
        fg,label=project(*key)
        overlap,pigment=iou(target,fg),iou(paint,label)
        seen[key]=(overlap+.035*pigment,overlap,pigment)
    for yaw in range(-180,180,15):
        for tilt in range(-50,51,10):
            measure(yaw,tilt)
    def distance(k,j):
        return np.hypot((k[0]-j[0]+180)%360-180,k[1]-j[1])
    def peaks():
        found=[]
        for key in sorted(seen,key=seen.get,reverse=True):
            if all(distance(key,k)>22 for k in found):
                found.append(key)
            if len(found)==3:
                break
        return found
    for coarse,fine in ((9,3),(3,1)):
        for y,p in peaks():
            for dy in range(-coarse,coarse+1,fine):
                for dp in range(-coarse,coarse+1,fine):
                    measure(y+dy,p+dp)
    best,second,_=peaks()
    merit,score,pigment=seen[best]
    difference=merit-seen[second][0]
    return dict(yaw=int(best[0]),pitch=int(best[1]),score=round(score,4),blue=round(pigment,4),
                alternative=list(second), margin=round(difference,4),ambiguous=bool(difference<.012),
                count=len(seen))


def compare(f,working):
    from PIL import Image
    if "angle" not in f["study"]:
        return
    pixels=np.asarray(working.resize((1024,1536),Image.Resampling.LANCZOS))
    fit=search(pixels)
    yaw,tilt=f["study"]["angle"]
    error=abs((fit["yaw"]-yaw+180)%360-180)
    fit.update(target=[yaw,tilt],yawError=error,tiltError=abs(fit["pitch"]-tilt))
    fit["status"]=("Ambiguous" if fit["ambiguous"] else "Shape drift" if fit["score"]<.90 else
                   "Off target" if max(fit["yawError"],fit["tiltError"])>8 else "Close")
    f["projectionFit"]=fit
