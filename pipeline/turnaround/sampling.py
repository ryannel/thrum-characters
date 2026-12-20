"""Common geometry for comparing the surface utility of different camera sets."""
import cv2
import numpy as np
from depth.rays import face_geometry
from raster import raster, sample
from clay.registration import rigid, MAIN
from clay.observations import DENSE


def areas(v,t,span):
    """Fixed HM08 comparison regions only. These never reach a shape update."""
    n,area = face_geometry(v,t)
    x,y,z = v[t].mean(1).T/span
    scalp = (y>.9)&(n[:,1]>.2)
    jaw = (y<-.95)&(y>-2.)&(n[:,1]<-.25)&(z>-1.25)&(abs(x)<.93)
    regions = dict(crown=scalp, forehead=scalp&(z>-.95), occiput=scalp&(z<=-.95),
                   underside=jaw, chin=jaw&(z>-.55), throat=jaw&(z<=-.55))
    return area,regions


def visible(v,t,normal,panels,*,confirmed=None):
    """Three fixed barycentric area samples per face. Never pool partial coverages by addition."""
    center = v[t].mean(1)
    sites = ((v[t]+center[:,None,:])*.5).reshape(-1,3)
    support = {}
    for key,o in panels.items():
        cam = rigid(o.cam)
        high = cam.resample(2)
        hit,_,d = raster(high.project(v),t,2*o.w,2*o.h)
        xy = high.project(sites)
        uv = cam.project(sites)[:,:2]
        incidence = (normal@cam.R[2]).repeat(3)
        mask = sample(o.sdf,uv)>2
        ok = (xy[:,0]>=0)&(xy[:,0]<2*o.w-1)&(xy[:,1]>=0)&(xy[:,1]<2*o.h-1)
        # One pixel in the tangent plane allows for the nearest centre.
        delta = abs(sample(d,xy[:,:2],cv2.INTER_NEAREST)-xy[:,2])
        observed = ok&mask&(incidence>0)&(delta*incidence < 1./high.scale)
        reliable = observed&(incidence>=.5)
        if confirmed is not None:
            reliable &= sample(confirmed[key].astype('uint8'),uv,cv2.INTER_NEAREST)>0
        support[key] = (observed,reliable,incidence)
    return support


def survey(v,t,span,panels,*,confirmed=None):
    area,regions = areas(v,t,span)
    normal,_ = face_geometry(v,t)
    samples = visible(v,t,normal,panels,confirmed=confirmed)
    weights = area.repeat(3)/3.
    result = {}
    for label,region in regions.items():
        roi = region.repeat(3)
        mass = weights*roi
        def total(which):
            return float(mass[which].sum())
        def union(keys):
            return np.logical_or.reduce([samples[k][1] for k in keys])
        main = union(MAIN)
        ring = union(DENSE[:8])
        full = union(DENSE)
        stats = dict(areaMm2=total(roi),mainMm2=total(main),ringMm2=total(ring),
            obliqueGainMm2=total(ring&~main),poleGainMm2=total(full&~ring),
            supportedMm2=total(full),blindMm2=total(~full),fraction=total(full)/total(roi),byView={})
        for k in DENSE:
            ob,good,inc = samples[k]
            # Projected sample density in native pixels per square mm.
            px = panels[k].cam.scale*4
            stats['byView'][k] = dict(visibleMm2=total(ob),supportedMm2=total(good),
                newOverMainMm2=total(good&~main),newOverRingMm2=total(good&~ring),
                exclusiveMm2=total(good&~union([s for s in DENSE if s!=k])),
                pxPerMm2=float((mass[good]*inc[good]).sum()*px**2/total(good)) if total(good)>0 else None)
        result[label] = stats
    return result


def detail(rgb):
    """Native spatial band energy on interior pixels. Noise can also increase it."""
    m = (rgb.min(2)<215).astype('uint8')
    interior = cv2.erode(m,np.ones((25,25),'uint8'))>0
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
    mid = cv2.GaussianBlur(gray,(0,0),1.25)
    low = cv2.GaussianBlur(mid,(0,0),4.)
    fine = abs(gray-mid)/np.maximum(1.,low)
    band = abs(mid-low)/np.maximum(1.,low)
    return dict(pixels=int(interior.sum()),fineP75=float(np.percentile(fine[interior],75)),
                mediumP75=float(np.percentile(band[interior],75)))
