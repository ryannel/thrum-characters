"""Measurements on stored arrays. Every displayed edge is in the RGB camera."""
import copy
import cv2
import numpy as np
from scipy.optimize import least_squares
from h3_block import axes, VIEWS
import bank
from capture_light import BROAD_EV, LUMA, coherent, linear
from sculpt.evidence import iou


def masks(rgb):
    a = np.asarray(rgb, dtype=np.int16)
    blue = (a[:,:,2]-a[:,:,0]>35) & (a[:,:,2]-a[:,:,1]>20)
    shape = (np.ptp(a, axis=2)>19) | (a.mean(2)<158) | blue
    _,labels,stats,_=cv2.connectedComponentsWithStats(shape.astype("uint8"))
    if len(stats)<2:
        raise ValueError("Check capture foreground")
    largest = (labels==1+stats[1:,4].argmax()).astype("uint8")
    body = cv2.morphologyEx(largest,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)).astype(bool)
    return body,blue&body


def geometry_check(cache, f, working, path):
    """Compare untouched framing against a prescribed camera. Never align the two masks here."""
    from PIL import Image
    from scipy.ndimage import distance_transform_edt
    with Image.open(path) as guide:
        raw=np.asarray(guide.convert("RGB"))
        rgb=np.asarray(working.resize(guide.size,Image.Resampling.LANCZOS))
    expected=raw.mean(2)<227
    colour=raw[:,:,2].astype(int)-raw[:,:,0]>35
    fg,blue=masks(rgb)
    if not expected.any() or not fg.any():
        raise ValueError("Missing subject in a camera comparison")
    def boundary(mask):
        return mask&~cv2.erode(mask.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)
    actual,goal=boundary(fg),boundary(expected)
    deltas=np.r_[distance_transform_edt(~goal)[actual], distance_transform_edt(~actual)[goal]]
    area=expected | fg
    comp=np.full_like(rgb,23)
    comp[area]=[81,147,143]
    comp[expected&~fg]=[63,147,255]
    comp[fg&~expected]=[255,135,47]
    comp[(blue&colour)&area]=[170,195,245]
    if colour.any():
        comp[(blue^colour)&fg&expected]=[225,85,157]
    f["images"]["deviation"]=bank.image(cache,comp)
    f["matching"]=dict(overlap=round(float(iou(expected,fg)),4),
                       pigment=round(float(iou(blue,colour)),4) if colour.any() else None,
                       contour90=round(float(np.percentile(deltas,90)),2), width=rgb.shape[1])

    # Limit candidate sample regions to interior, mutually visible pixels.
    # Later texture fitting still needs shading, visibility and consistency checks.
    inside = distance_transform_edt(fg & expected & ~blue & ~colour)>8
    eligible = (np.asarray(rgb)[:,:,0]>np.asarray(rgb)[:,:,2]) & (np.ptp(rgb,axis=2)>22) & inside
    support = np.full_like(rgb,20)
    support[area]=[115,76,108]
    support[fg&expected]=[188,127,45]
    support[(blue|colour)&area]=[55,111,205]
    support[eligible]=rgb[eligible]
    f["images"]["candidate"]=bank.image(cache,support)
    f["matching"]["interior"]=round(float(eligible.sum()/expected.sum()),4)


def exposure(im, eyes):
    """Frontal screen on the native RGB. Shape, pigmentation and illumination all contribute."""
    x, y, d = eyes
    if d < 32 or min(x, y, im.width-x, im.height-y) < d:
        raise ValueError("Check front eye positions")
    crop = linear(im.crop((x-d, y-d, x+d+1, y+d+1)).convert("RGB"))
    lum = crop @ LUMA
    yy, xx = np.mgrid[-d:d+1,-d:d+1] / d
    def area(u, v, w, h):
        return ((xx-u)/w)**2 + ((yy-v)/h)**2 <= 1
    def med(region):
        return np.r_[np.median(crop[region], axis=0), np.median(lum[region])]
    regions = dict(forehead=(.32, -.66, .18, .115),
                   temple=(.80, -.13, .075, .105), cheek=(.59, .39, .15, .12))
    sample = area(0, .39, .11, .13)
    shift = {}
    for label, (u,v,w,h) in regions.items():
        left, right = area(-u,v,w,h), area(u,v,w,h)
        shift[label] = round(coherent(med(right), med(left)), 3)
        sample |= left | right
    side = float(np.median(list(shift.values())))
    # A local bright tail is useful for ranking suspects only. A light mark can score too.
    smooth = cv2.GaussianBlur(lum, (0,0), .075*d)
    bright = np.log2((lum[sample]+1e-4)/(smooth[sample]+1e-4))
    return dict(pairs=shift, side=side, flag=abs(side)>BROAD_EV,
                tail=round(float(np.percentile(bright,99)),3),
                clipped=round(float((crop[sample].max(axis=1)>=.999).mean()),5))


def unit(n):
    return n / np.maximum(1e-8, np.linalg.norm(n, axis=2, keepdims=True))


def angle(a, b):
    return np.degrees(np.arccos(np.clip((a*b).sum(-1), -1, 1)))


def byte(image):
    return np.clip(np.rint(image*255), 0, 255).astype("uint8")


def paint(cache, n, z, mask):
    # Signed model channels as returned. Interpolation only for display.
    lo, hi = np.percentile(z[mask], (1, 99))
    gray = byte((hi-z)/max(1e-5, hi-lo))
    vector = byte(n*.5 + .5)
    change = np.zeros_like(z)
    change[1:-1,1:-1] = np.hypot(angle(n[2:,1:-1], n[:-2,1:-1]),
                                 angle(n[1:-1,2:], n[1:-1,:-2]))
    heat = cv2.applyColorMap(byte(change/15), cv2.COLORMAP_INFERNO)[:, :, ::-1].copy()
    for item in (gray, vector, heat):
        item[~mask] = 18
    return [bank.image(cache, item) for item in (gray, vector, heat)]


def boundary_indices(blue, body, split):
    """Choose sampling locations from the two masks alone, before any map is read."""
    dist = cv2.distanceTransform(blue.astype('uint8'), cv2.DIST_L2, 5)
    dist -= cv2.distanceTransform((~blue).astype('uint8'), cv2.DIST_L2, 5)
    dy, dx = np.gradient(cv2.GaussianBlur(dist, (0, 0), 1.5))
    norm = np.maximum(1e-6, np.hypot(dx, dy))
    y, x = np.where((dist==1) & split & (cv2.distanceTransform(body.astype('uint8'), cv2.DIST_L2, 5)>13))
    shifts = np.array([-10,-6,-2,2,6,10])[:, None] - .5
    i = np.rint(y+shifts*dy[y,x]/norm[y,x]).astype(int)
    j = np.rint(x+shifts*dx[y,x]/norm[y,x]).astype(int)
    keep = ((i>=0)&(i<len(blue))&(j>=0)&(j<blue.shape[1])).all(0)
    i,j = i[:,keep], j[:,keep]
    take = ((dist[i[:3],j[:3]] < 0).all(0) & (dist[i[3:],j[3:]] > 0).all(0))
    i,j = i[:,take],j[:,take]
    if i.shape[1] < 30:
        return None
    return y[keep][take],x[keep][take],i,j


def boundary(n, z, blue, body, region, split, *, samples=None):
    """Compare four-pixel chords at the edge and on two parallel strips +/- 8 px."""
    location=boundary_indices(blue,body,split)
    if location is None:
        return None
    _,_,i,j=location
    if samples is not None:
        samples.append(location)
    samples = n[i,j]
    turns = angle(samples[::2], samples[1::2])
    steps = np.abs(z[i[::2],j[::2]] - z[i[1::2],j[1::2]])
    return dict(region=region, count=i.shape[1], turn=round(float(np.median(turns[1])),2),
                near=round(float(np.median(turns[[0,2]])),2),
                p90=round(float(np.percentile(turns[1],90)),2),
                ratio=round(float(np.median(steps[1])/max(1e-7,np.median(steps[[0,2]]))),2))


def subject_range(rgb,z,n,*,transition=True):
    """Keep the pointmap's foreground cluster. Sapiens predicts extreme
    negative Z on background despite some finite front-facing normals."""
    from h3_colour import pigment
    a=rgb.astype("int16")
    colour=((a[:,:,0]-a[:,:,2]>14)&(a[:,:,0]-a[:,:,1]>4))|pigment(a)
    sample=np.isfinite(z)&(z>0)&(n[:,:,2]>.055)&colour
    if sample.sum()<100:
        raise ValueError("No usable subject depth")
    valid=sample&(np.abs(z-np.median(z[sample]))<.85)
    regular=cv2.morphologyEx(valid.astype('uint8'),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    if transition:
        # A soft blend can be neither warm nor blue. Keep measured, interior
        # rays close to ink, without bridging open background or interpolating.
        _,regions,_,_=cv2.connectedComponentsWithStats(1-regular,connectivity=4)
        outside=np.unique(np.r_[regions[0,:],regions[-1,:],regions[:,0],regions[:,-1],0])
        enclosed=~np.isin(regions,outside)
        near=cv2.distanceTransform((~pigment(a)).astype("uint8"),cv2.DIST_L2,5)<.055*len(z)
        # A bright violet blend can exceed 205 in mean RGB. Brightness
        # alone cannot invalidate rays inside a closed colour boundary.
        eligible=near&enclosed&(z>0)&(n[:,:,2]>.055)&(np.abs(z-np.median(z[valid]))<.85)
        if transition=="dark":
            # The archived classifier deferred geometric checks until
            # after finding the largest component.
            eligible=near&enclosed&(a.mean(2)<205)
        regular[eligible]=1
    count,labels,stats,_=cv2.connectedComponentsWithStats(regular)
    if count<2:
        raise ValueError("No valid depth component")
    keep=(labels==1+stats[1:,4].argmax())&np.isfinite(z)&(z>0)&(n[:,:,2]>.055)
    keep&=np.abs(z-np.median(z[valid]))<.85
    if keep.sum()<100 or np.ptp(np.percentile(z[keep],(1,99)))<1e-5:
        raise ValueError("Degenerate depth display")
    return keep


def channels(cache, f, working, arrays, fields, source=None,*,current=False):
    w,h = f["size"]
    f["placement"] = {}
    points = arrays["pose"]*np.array([w,h,1])
    f["joints"] = np.round(points, 4).tolist()
    a,b = points[1,:2],points[2,:2]
    if f["study"]["view"] == "front" and .02*h < np.linalg.norm(a-b) < .065*h:
        f["focusEyes"] = np.rint([*((a+b)/2),np.linalg.norm(a-b)]).astype(int).tolist()
    for suffix in ("", "_crop"):
        region = fields["regions"][suffix or "full"]
        box = region["box"]
        x,y,r,b = box
        rgb = np.asarray(working.crop((round(x*working.width/w),round(y*working.height/h),
                                       round(r*working.width/w),round(b*working.height/h)))
                         .resize(tuple(region["size"]))).astype("int16")
        fg = (np.ptp(rgb, axis=2)>22) | (rgb.mean(2)<157)
        mask = cv2.morphologyEx(fg.astype('uint8'),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8)).astype(bool)
        if mask.sum()<100:
            raise ValueError("Check foreground")
        blue = (rgb[:,:,2]-rgb[:,:,0]>35) & (rgb[:,:,2]-rgb[:,:,1]>20)
        n = unit(arrays["normal"+suffix])
        z = arrays["pointmap"+suffix][:,:,2]
        if current:
            mask=subject_range(rgb,z,n,transition="dark" if current=="dark" else current!="archive")
            lo,hi=np.percentile(z[mask],(1,99))
            f.setdefault("ranges",{})[suffix or "full"]=dict(
                near=round(float(lo),5),far=round(float(hi),5),pixels=int(mask.sum()))
        ids = ("nearDepth","nearNormal","nearBend") if suffix else ("depth","normal","bend")
        for key, path in zip(ids, paint(cache,n,z,mask)):
            f["images"][key] = path
            f["placement"][key] = [x,y,r-x,b-y]
        if not suffix:
            f["blue"] = round(float((blue&mask).sum()/mask.sum()),4)
            if source:
                from h3_colour import exclude, pigment
                from PIL import Image
                with Image.open(source) as full:
                    same=np.asarray(full.convert("RGB").resize(tuple(region["size"]),Image.Resampling.LANCZOS))
                veto=exclude(same)
                marked=same.copy()
                marked[veto]=[237,154,38]
                marked[pigment(same)]=[41,60,159]
                f["images"]["excluded"]=bank.image(cache,marked)
                f["placement"]["excluded"]=[x,y,r-x,b-y]
            continue
        yy,xx = np.indices(z.shape)
        upper = yy < len(z)*.525
        f["edge"] = [s for s in (boundary(n,z,blue,mask,"Upper",upper),
                                   boundary(n,z,blue,mask,"Lower",~upper)) if s]
        if "normal_control" in arrays:
            target = np.hypot(xx/768-.5, (yy/1024-.53)*4/3)
            ring = (np.abs(target-.05) < .004)&mask
            delta = angle(n,unit(arrays["normal_control"]))
            if ring.any():
                # Align only a global affine offset and scale using distant foreground.
                # No values from the marked patch enter this calibration.
                control_z = arrays["pointmap_control"][:,:,2]
                stable = (target>.11)&mask
                if current:
                    same=np.isfinite(control_z)&(control_z>0)&(np.abs(control_z-np.median(z[mask]))<.85)
                    stable&=same
                    ring&=same
                    if min(stable.sum(),ring.sum())<100:
                        raise ValueError("Check negative control support")
                design = np.c_[control_z[stable],np.ones(stable.sum())]
                slope,offset = np.linalg.lstsq(design,z[stable],rcond=None)[0]
                spread = np.ptp(np.percentile(z[mask],(1,99)))
                residual = np.abs(slope*control_z + offset - z)/max(1e-6,spread)
                f["control"] = dict(median=round(float(np.median(delta[ring])),2),
                                    p90=round(float(np.percentile(delta[ring],90)),2),
                                    outer=round(float(np.median(delta[stable])),2),
                                    zMedian=round(float(np.median(residual[ring])),5),
                                    zOuter=round(float(np.median(residual[stable])),5),
                                    clear=bool(not blue[target<.06].any()))
                heat = cv2.applyColorMap(byte(delta/12),cv2.COLORMAP_INFERNO)[:,:,::-1].copy()
                heat[~mask]=18
                f["images"]["control"] = bank.image(cache,heat)
                f["placement"]["control"] = [x,y,r-x,b-y]
                if source and f["control"]["clear"]:
                    from h3_colour import spot
                    from PIL import Image
                    with Image.open(source) as original:
                        patch=original.crop(box).resize(tuple(region["input"]), Image.Resampling.LANCZOS)
                        rgb_control=spot(patch.convert("RGB"))
                    depth_change=cv2.applyColorMap(byte(residual/.05),cv2.COLORMAP_INFERNO)[:,:,::-1].copy()
                    depth_change[~mask]=18
                    for key,img in (("controlZ",depth_change),("spot",np.asarray(rgb_control))):
                        f["images"][key]=bank.image(cache,img)
                        f["placement"][key]=[x,y,r-x,b-y]


# Goliath 308 layout. Wrists are 62 and 41, not COCO's hips at 9 and 10.
PAIRS = [(5,6), (7,8), (9,10), (11,12), (13,14), (15,18), (17,20), (62,41)]


def points(f):
    p = np.array(f["joints"])[np.ravel(PAIRS)]
    x,y,w,h = f["box"]
    return (p[:,:2]-[x+w/2,y+h/2])/h, p[:,2]


def evaluate(frames,*,profile="Left",pose_parameters=False):
    """Two orthographic anchors, all other views independent. No target yaw in optimiser."""
    frames = copy.deepcopy(frames)
    front,fc = points(frames["Front"])
    if profile not in ("Left","Right"):
        raise ValueError("Orthogonal side required")
    side,sc = points(frames[profile])
    # Enforce paired depths on the anchor, suppress guessed occluded-side scatter.
    depth = (-1 if profile=="Left" else 1)*side[:,0].reshape(-1,2).mean(axis=1).repeat(2)
    xyz = np.column_stack((front[:,0], front[:,1], depth))
    for label, f in frames.items():
        target = VIEWS[f["study"]["view"]]
        p,c = points(f)
        weight = np.sqrt(np.clip(c*fc, .02,1))
        def offsets(params):
            yaw, el, scale, u, v = params
            return (xyz @ axes(yaw, el)[:2].T) * scale + [u,v] - p
        def fit(mask):
            def residual(params):
                return (offsets(params)[mask]*weight[mask,None]).ravel()
            return min((least_squares(residual, [a,0,1,0,0], loss="soft_l1", f_scale=.01,
                                      bounds=([-360,-65,.7,-.4,-.4], [360,65,1.55,.4,.4]))
                        for a in (-135,-45,45,135)), key=lambda r:r.cost)
        result = fit(np.ones(len(c),dtype=bool))
        yaw, pitch = result.x[:2]
        yaw = (yaw+180)%360-180
        rms = float(np.sqrt(np.mean(np.sum(offsets(result.x)**2,axis=1))))
        delta = abs((yaw-target[0]+180)%360-180)
        # Compare with a fit excluding both wrists, which may drift or turn.
        alt = fit(np.arange(len(c)) < len(c)-2)
        swing = abs((alt.x[0]-yaw+180)%360-180)
        status = "Anchor" if label in ("Front",profile) else (
            "Check pose" if rms>.025 or swing>8 else
            "Off target" if delta>8 or abs(pitch-target[1])>8 else "Near target")
        f["camera"] = dict(target=target, yaw=round(float(yaw),1), pitch=round(float(pitch),1),
                           residual=round(rms,4), status=status, wristSensitivity=round(float(swing),1))
        if pose_parameters:
            f["camera"].update(profile=profile,scale=round(float(result.x[2]),6),
                               offset=np.round(result.x[3:],6).tolist())
    return frames
