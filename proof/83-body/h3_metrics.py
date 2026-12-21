"""Measurements on stored arrays. Every displayed edge is in the RGB camera."""
import copy
import cv2
import numpy as np
from scipy.optimize import least_squares
from h3_block import axes, VIEWS
import bank
from capture_light import BROAD_EV, LUMA, coherent, linear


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


def boundary(n, z, blue, body, region, split):
    """Compare four-pixel chords at the edge and on two parallel strips +/- 8 px."""
    dist = cv2.distanceTransform(blue.astype('uint8'), cv2.DIST_L2, 5)
    dist -= cv2.distanceTransform((~blue).astype('uint8'), cv2.DIST_L2, 5)
    dy, dx = np.gradient(cv2.GaussianBlur(dist, (0, 0), 1.5))
    norm = np.maximum(1e-6, np.hypot(dx, dy))
    y, x = np.where((dist==1) & split & (cv2.distanceTransform(body.astype('uint8'), cv2.DIST_L2, 5)>13))
    shifts = np.array([-10,-6,-2,2,6,10])[:, None] - .5
    i = np.rint(y+shifts*dy[y,x]/norm[y,x]).astype(int)
    j = np.rint(x+shifts*dx[y,x]/norm[y,x]).astype(int)
    keep = ((i>=0)&(i<len(n))&(j>=0)&(j<n.shape[1])).all(0)
    i,j = i[:,keep], j[:,keep]
    take = ((dist[i[:3],j[:3]] < 0).all(0) & (dist[i[3:],j[3:]] > 0).all(0))
    i,j = i[:,take],j[:,take]
    if i.shape[1] < 30:
        return None
    samples = n[i,j]
    turns = angle(samples[::2], samples[1::2])
    steps = np.abs(z[i[::2],j[::2]] - z[i[1::2],j[1::2]])
    return dict(region=region, count=i.shape[1], turn=round(float(np.median(turns[1])),2),
                near=round(float(np.median(turns[[0,2]])),2),
                p90=round(float(np.percentile(turns[1],90)),2),
                ratio=round(float(np.median(steps[1])/max(1e-7,np.median(steps[[0,2]]))),2))


def channels(cache, f, working, arrays, fields):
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
        ids = ("nearDepth","nearNormal","nearBend") if suffix else ("depth","normal","bend")
        for key, path in zip(ids, paint(cache,n,z,mask)):
            f["images"][key] = path
            f["placement"][key] = [x,y,r-x,b-y]
        if not suffix:
            f["blue"] = round(float((blue&mask).sum()/mask.sum()),4)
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


# Goliath 308 layout. Wrists are 62 and 41, not COCO's hips at 9 and 10.
PAIRS = [(5,6), (7,8), (9,10), (11,12), (13,14), (15,18), (17,20), (62,41)]


def points(f):
    p = np.array(f["joints"])[np.ravel(PAIRS)]
    x,y,w,h = f["box"]
    return (p[:,:2]-[x+w/2,y+h/2])/h, p[:,2]


def evaluate(frames):
    """Two orthographic anchors, all other views independent. No target yaw in optimiser."""
    frames = copy.deepcopy(frames)
    front,fc = points(frames["Front"])
    side,sc = points(frames["Left"])
    # Enforce paired depths on the anchor, suppress guessed occluded-side scatter.
    depth = -side[:,0].reshape(-1,2).mean(axis=1).repeat(2)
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
        status = "Anchor" if label in ("Front","Left") else (
            "Check pose" if rms>.025 or swing>8 else
            "Off target" if delta>8 or abs(pitch-target[1])>8 else "Near target")
        f["camera"] = dict(target=target, yaw=round(float(yaw),1), pitch=round(float(pitch),1),
                           residual=round(rms,4), status=status, wristSensitivity=round(float(swing),1))
    return frames
