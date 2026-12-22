"""Measure the front photograph and its field predictions without fitting a body.

The crop alignment has three unconstrained angles per window. It never warps
the pixels or the target. Hold out alternating spatial blocks from estimation.
"""
import argparse
import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from h3_body import HERE, RAW, HEIGHT, read, digest
from h3_cameras import prepare_front, read_photo
from h3_local_relief import extra
from h3_review_detail import REGIONS
from sculpt.surface import unit
from sculpt.store import atomic, encode
from depth.rays import interior

JOB = "blend48"
BASELINE = "0a650e64f666e901c5c1102316fe10755e93b4c747233f92125ccadacfe2d282"
RUN = RAW.parent / "front"
PIN = HERE / "front-evidence.json"


def front():
    pins = read(HERE / "h3-turns.json")["files"]
    return prepare_front(read_photo(JOB,pins,HEIGHT,factor=2))


def source_windows():
    """Private native windows on exactly the original front, including torso."""
    base = RAW / JOB
    more = extra(JOB,read(HERE/"h3-sensors.json")[JOB])
    fields = read(base/"fields.json")
    files = read(HERE/"h3-turns.json")["files"][JOB]
    for name in ("fields.npz","fields.json","image.png"):
        if digest(base/name)!=files[name]:
            raise ValueError("Restore the original "+name)
    boxes = dict(fields["regions"], **more)
    with (np.load(base/"fields.npz",allow_pickle=False) as arrays,
          np.load(base/"tiles.npz",allow_pickle=False) as tiles,
          Image.open(base/"image.png") as original):
        for region, (suffix,_) in dict(REGIONS, torso=("_crop","torso")).items():
            box = boxes[suffix]["box"]
            target = tiles if suffix in more else arrays
            n = unit(target["normal"+suffix])
            z = target["pointmap"+suffix][:,:,2]
            rgb = original.crop(box).convert("RGB").resize(z.shape[::-1],Image.Resampling.LANCZOS)
            yield region, box, n, z, np.asarray(rgb)


def pairs():
    """Reconstruct the archived common domain, without any geometry selection."""
    from h3_local import check, sample
    with np.load(RAW/JOB/"fields.npz",allow_pickle=False) as main:
        n = unit(main["normal"])
        z = main["pointmap"][:,:,2]
    frame = read(RAW/JOB/"fields.json")["regions"]["full"]["box"][2:]
    for region, box, local, zl, rgb in source_windows():
        whole = unit(sample(n,box,zl.shape,frame))
        zw = sample(z,box,zl.shape,frame)
        prior, a, b, warm = check((whole,zw),(local,zl),rgb)
        valid = cv2.erode((a & b & warm).astype("uint8"), np.ones((9,9),np.uint8)).astype(bool)
        if int(valid.sum())!=prior["common"]:
            raise ValueError("Different crop mask")
        yield region, box, whole, local, valid


def angle(a,b):
    if a.shape!=b.shape or a.shape[-1]!=3 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected finite direction pairs")
    # atan2 remains accurate when two unit normals are nearly identical.
    u, v = unit(a.astype(float)), unit(b.astype(float))
    if np.any(np.linalg.norm(u,axis=-1)<.999) or np.any(np.linalg.norm(v,axis=-1)<.999):
        raise ValueError("Missing direction")
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u,v),axis=-1),(u*v).sum(axis=-1)))


def distribution(error):
    count = len(error)
    if not count or not np.isfinite(error).all():
        raise ValueError("No verifiable angular error")
    return dict(count=count, median=round(float(np.median(error)),4),
                p95=round(float(np.percentile(error,95)),4),
                within5=int((error<=5).sum()), over10=int((error>10).sum()))


def calibrate(whole, local, valid, *, block=96):
    """Single rotation per sensor. Reserve half the spatial blocks for checking."""
    if whole.shape!=local.shape or local.shape!=(*valid.shape,3) or block<1:
        raise ValueError("Mismatched sensor pair")
    y,x = np.nonzero(valid)
    train = (y//block+x//block)%2==0
    a,b = whole[valid].astype(float), local[valid].astype(float)
    if min(int(train.sum()),int((~train).sum())) < 8 or np.linalg.matrix_rank(b[train])<2:
        raise ValueError("Insufficient independent directions")
    turn = Rotation.align_vectors(unit(a[train]),unit(b[train]))[0]
    adjusted = turn.apply(b)
    before, after = angle(a,b), angle(a,adjusted)
    report = dict(block=block,full=distribution(before), fitted=int(train.sum()),
                  heldBefore=distribution(before[~train]),heldAfter=distribution(after[~train]),
                  rotvecDeg=turn.as_rotvec(degrees=True).round(5).tolist())
    return turn.as_matrix(), report


def contradiction(view, *, degrees=5., margin=0.):
    """Lower bound for an exact range stamp on either pixel-grid diagonal.

    Each triangle incident on a pixel contains at least one axial edge at
    that pixel. Its normal must be perpendicular to that edge. Even the best
    such plane misses by asin(abs(dot(unit(edge),target))). Taking the minimum
    over four candidates weakens the bound and removes tie-order dependence.
    With a depth tolerance at each endpoint, the step can move by twice
    the tolerance. The minimum over that interval is zero at a sign change,
    otherwise at an endpoint (the other stationary point is a maximum).
    """
    inside = interior(view.valid,1)
    y,x = np.nonzero(inside)
    z = view.z
    n = unit(view.normal[inside].astype(float))
    best = np.full(len(x),90.)
    if not len(x) or not 0 <= margin < np.inf or not 0 <= degrees < 90:
        raise ValueError("Need interior samples and finite tolerances")
    slack = 2*margin*view.camera.scale
    for dx,dy in ((0,-1),(-1,0),(0,1),(1,0)):
        dz = (z[y+dy,x+dx].astype(float)-z[y,x])*view.camera.scale
        tilt = n[:,0]*dx-n[:,1]*dy
        low, high = ((tilt+n[:,2]*step)/np.hypot(1.,step) for step in (dz-slack,dz+slack))
        s = np.where(low*high<=0,0.,np.minimum(np.abs(low),np.abs(high)))
        best = np.minimum(best,np.degrees(np.arcsin(s.clip(0,1))))
    i = best.argmax()
    return dict(inside=len(x), valid=int(view.valid.sum()),threshold=degrees,marginMm=1000*margin,
                oneOrMoreDegrees=int((best>=1).sum()),incompatible=int((best>degrees).sum()),
                worstXY=[int(x[i]),int(y[i])],worstDegrees=round(float(best[i]),4))


def finger_gaps(mask, points):
    """Longest clear run on the chord between adjacent distal finger joints."""
    gaps=[]
    for base in (21,42):
        hand=points[base:base+20,:2].reshape(5,4,2)
        samples=(hand[:,0]+hand[:,1])*.5
        for a,b in zip(samples,samples[1:]):
            count=int(np.ceil(np.linalg.norm(b-a)*4))
            x,y=np.rint(np.linspace(a,b,count+1).T).astype(int)
            if (count<2 or x.min()<0 or x.max()>=mask.shape[1] or
                    y.min()<0 or y.max()>=len(mask) or not mask[y[0],x[0]] or not mask[y[-1],x[-1]]):
                raise ValueError("Unreliable finger landmarks")
            values=mask[y,x]
            changes=np.flatnonzero(np.diff(values)).reshape(-1,2)
            step=np.linalg.norm(b-a)/count
            gaps.append(round(float((changes[:,1]-changes[:,0]).max(initial=0)*step),2))
    return gaps


def thigh_gap(mask, joints):
    """Thin foreground clearance on the hip-to-knee axis, centred between legs."""
    hip = np.mean(joints[[9,10],:2],axis=0)
    knee = np.mean(joints[[11,12],:2],axis=0)
    # Include the narrowest part of the upper thighs below the first opening.
    p = np.linspace(hip,knee,round(knee[1]-hip[1])+1)
    y = np.rint(p[:,1]).astype(int)
    x = np.arange(mask.shape[1])[None,:]
    mid = p[:,0,None]
    left = np.where(mask[y]&(x<mid),x,-1).max(1)
    right = np.where(mask[y]&(x>=mid),x,mask.shape[1]).min(1)
    if np.any(left<0) or np.any(right==mask.shape[1]):
        raise ValueError("Missing leg outline")
    clear = right-left-1
    # Ignore the first small taper at the top. Inspect the interval between
    # the widest initial opening and the knee, including any later contacts.
    peak = int(clear[:len(y)//2].argmax())
    lo = peak + int(clear[peak:].argmin())
    return dict(minimum=int(clear[lo]),row=int(y[lo]),nearContactRows=int((clear[peak:]<3).sum()))


def separation(photo):
    from h3_outline import silhouette
    result={}
    with Image.open(RAW/JOB/"image.png") as image:
        for w,h in ((682,1023),(1364,2046),image.size):
            size = w/photo.rgb.shape[1]
            xy = (photo.joints[:,:2]+.5)*size-.5
            if (h,w)==photo.view.z.shape:
                mask=photo.view.foreground
            elif (w,h)==image.size:
                # The large full-image morphology is irrelevant to the small
                # test regions. Use the same colour classifier on the chords.
                rgb=np.asarray(image.convert("RGB"))
                a=rgb[:,:,0].astype("int16")
                mask=(a-rgb[:,:,2]>18)&(a-rgb[:,:,1]>6)
            else:
                mask=silhouette(np.asarray(image.resize((w,h),Image.Resampling.LANCZOS)))
            result[str(h)] = dict(fingers=finger_gaps(mask,xy),thigh=thigh_gap(mask,xy))
    return result


def diagnose():
    p = front()
    panels = {k:calibrate(a,b,m)[1] for k,_,a,b,m in pairs()}
    return dict(schema=1, job=JOB, photo=read(HERE/"h3-turns.json")["files"][JOB],
                tiles=read(HERE/"h3-sensors.json")[JOB],view=p.view.record(),
                bound=contradiction(p.view), withSlack=contradiction(p.view,margin=.001),
                windows=panels, separation=separation(p))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args=cli.parse_args()
    result=diagnose()
    if args.check:
        if result!=read(PIN):
            raise ValueError("Front predictions have changed")
    else:
        RUN.mkdir(parents=True,exist_ok=True)
        atomic(RUN/"evidence.json",encode(result))
    print(result["bound"],result["withSlack"],result["separation"])
    for k,d in result["windows"].items():
        print(k,d["rotvecDeg"],d["heldBefore"]["median"],d["heldAfter"]["median"])
