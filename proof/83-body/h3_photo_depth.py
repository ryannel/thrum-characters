"""Camera-axis relief from the pointmap predictions alone, in metres towards camera."""
import argparse
import time
import cv2
import numpy as np

import h3_photo_maps as photo
from h3_photo_maps import OUT, batches, quantiles, mosaic, fresh
from h3_photo_normals import blank
from h3_photo_composite import priority
from h3_phase_audit import combine
from depth.photo_fields import trend
import h3_photo_period as period

# The existing Orla reference centre and scale under the 1.71 m design
# assumption. Never infer scale from a normal or a sculpted surface.
SCALE,BIAS = -1.6472381380788241,2.217295339357292
LIMIT = .25


def foreground(mask,repeated=True):
    with np.load(photo.BASE/"samples/samples.npz",allow_pickle=False) as data:
        raw = [data["pointmap"+str(i)][:,:,2] for i in ((0,2,1,3) if repeated else (0,))]
    z = combine(raw)
    valid = mosaic.centre_mask(mask,photo.FRAME,z.shape)&(z>0)
    value = (z.astype(float)*SCALE+BIAS).astype("f")
    return mosaic.Field("body",photo.FRAME,value,valid)


def export(home,mask,out,missing,stats):
    stats.update(image=photo.PHOTO,outline=photo.outline_id(mask),
                 samples=photo.SAMPLES,grid=list(photo.SIZE),visible=int(mask.sum()),extended=int(missing.sum()),
                 units="metres",positive="toward camera",transform=[SCALE,BIAS],range=[-LIMIT,LIMIT],
                 zero=32768,metresPerStep=LIMIT/32767)
    stats["noDirect"] = photo.save(home/"depth-extended.png",missing.astype("uint8")*255)
    data = np.zeros(mask.shape,np.uint16)
    maximum = 0.
    for x,y in batches(mask):
        z = out[y,x].astype(float)
        if not np.isfinite(z).all() or abs(z).max()>LIMIT:
            raise ValueError("Check every visible range before encoding")
        q = np.rint(z*(32767./LIMIT)+32768.).astype("uint16")
        data[y,x] = q
        maximum = max(maximum,float(np.abs(z-(q.astype(float)-32768.)*(LIMIT/32767)).max()))
    stats.update(png=photo.save(home/"depth16.png",data),maxErrorMicrons=round(maximum*1.e6,6))
    out.flush()
    stats["field"] = photo.sha(home/"depth.npy")
    photo.write_report(home/"depth.json",stats)


def global_map(mask,home,repeat):
    ref = foreground(mask,repeat)
    out = blank(home,"depth",mask,channels=1)
    missing = np.zeros_like(mask)
    for x,y in batches(mask):
        out[y,x],mass = ref.read(x,y)
        missing[y,x] = mass<1.e-6
    return out,missing,dict(windows={},bodyCount=4 if repeat else 1)


def anchors(reference,local):
    """Balance spatial coverage. Alternate small blocks for reporting."""
    keep = cv2.erode(local.mass,np.ones((21,21),"uint8"),borderType=cv2.BORDER_CONSTANT,borderValue=0)>.99
    j,i = np.nonzero(keep[::4,::4])
    j,i = j*4,i*4
    a,b,c,d = local.box
    w,h = local.mass.shape[::-1]
    u,v = a+(i+.5)*(c-a)/w-.5,b+(j+.5)*(d-b)/h-.5
    main,mass = reference.read(u,v)
    even = (i//32+j//32)%2==0
    use = mass>.99
    return (u[use],v[use],local.values[j,i][use].astype(float),
            main[use].astype(float),even[use])


def calibrate(reference,field,*,adjust=True,spacing=144.):
    """Set broad shape from body depth, local relief from local depth."""
    u,v,z,t,fit = anchors(reference,field)
    x,y,a,b = (q[fit] for q in (u,v,z,t))
    slope,bias = trend.line(a,b)
    pred = z*slope+bias
    metadata = dict(affine=[slope,bias],samples=int(fit.sum()),check=int((~fit).sum()),
                    uncorrectedMm=quantiles(abs(pred[~fit]-t[~fit])*1000))
    corr = None
    if adjust:
        # A crop can change apparent camera tilt and even the image's
        # depth scale. Measure the scale on variation *within* each
        # neighbourhood after accounting for those low frequencies.
        target = np.column_stack((pred[fit],b))
        coarse = trend.fit(x,y,target,field.box,192.,penalty=.02,knee=.005)
        high = target-coarse.read(x,y)
        ratio,_ = trend.line(-high[:,0],high[:,1],knee=.002)
        slope *= -ratio
        bias = float(np.median(b-a*slope))
        corr = trend.fit(x,y,b-(a*slope+bias),field.box,spacing,penalty=.012,knee=.002)
        metadata.update(rescale=-ratio,correction=corr.record())
        pred = z*slope+bias+corr.read(u,v)
    metadata.update(fit=[slope,bias],correctedMm=quantiles(abs(pred[~fit]-t[~fit])*1000))
    return (slope,bias,corr),metadata


def project(field,calibration,x,y):
    slope,bias,corr = calibration
    z,mass = field.read(x,y)
    value = z.astype(float)*slope+bias
    if corr is not None:
        value += corr.read(x,y)
    return value.astype("f"),mass


def compose(home,mask,key):
    # Keep the original calibration when changing the prediction support.
    prior = photo.traced() if key=="adaptive" else mask
    ref = foreground(prior)
    spec,records = photo.measures("pointmap")
    out = blank(home,"depth",mask,channels=1)
    total = np.zeros_like(mask,dtype="f")
    moments = np.zeros_like(mask,dtype=float)
    stats = dict(measurements=photo.sha(photo.DEST/"pointmap"/"measurements.json"),method=key,
                 windows={},bodyCount=4,reserved=sorted(k for k,r in spec["windows"].items() if r["reserve"]))
    for name,row in sorted(spec["windows"].items()):
        if row["reserve"]:
            continue
        field = fresh(mask,name,spec,records,"pointmap")
        box = field.box
        px = (box[2]-box[0])/field.mass.shape[1]
        calibration = field if mask is prior else fresh(prior,name,spec,records,"pointmap")
        spacing = {"short":80.,"long":256.}.get(key,144.)
        cal,meta = calibrate(ref,calibration,adjust=key!="nested",spacing=spacing)
        if key in ("period","short","long","adaptive"):
            field,meta["carrier"] = period.adjust(field,adaptive=key=="adaptive")
        for x,y in batches(mask,box):
            value,mass = project(field,cal,x,y)
            weight = priority(x,y,box)*mosaic.smoothstep(mass*3.)*(2./px)**2
            if row["level"]=="anchor" and key!="nested":
                weight *= 3.
            out[y,x] += value*weight
            moments[y,x] += value.astype(float)**2*weight
            total[y,x] += weight
        stats["windows"][name] = dict(meta,box=list(box),level=row["level"])
        print(name,np.round(meta["uncorrectedMm"][:2],3),np.round(meta["correctedMm"][:2],3),flush=True)
    missing = np.zeros_like(mask)
    for x,y in batches(mask):
        mass = np.maximum(1.e-9,total[y,x])
        value = out[y,x]/mass
        moments[y,x] = np.sqrt(np.maximum(0.,moments[y,x]/mass-value.astype(float)**2))
        use = total[y,x]<1.e-6
        if use.any():
            value[use],direct = ref.read(x[use],y[use])
            missing[y[use],x[use]] = direct<1.e-6
        out[y,x] = value
    stats["bodyFallback"] = int((mask&(total<1.e-6)).sum())
    stats["betweenMm"] = quantiles(moments[mask]*1000.)
    print("Spread",stats["betweenMm"])
    stats["dispersion"] = photo.save(home/"depth-spread.png",np.rint(moments*1.e6).clip(0,65535).astype("uint16"))
    return out,missing,stats


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("method",choices=("body","basic","nested","balanced","period","short","long","adaptive"))
    args = cli.parse_args()
    cv2.setNumThreads(1)
    start = time.monotonic()
    key = args.method
    mask = photo.source() if key in ("body","basic","nested") else photo.traced()
    if key=="adaptive":
        mask = photo.checked_outline()
    home = OUT/key
    home.mkdir(exist_ok=True,parents=True)
    if key in ("body","basic"):
        result = global_map(mask,home,key=="basic")
    else:
        result = compose(home,mask,key)
    export(home,mask,*result)
    info = result[-1]
    print("Saved",home,info["field"],info["extended"],round(time.monotonic()-start,1))


if __name__=="__main__":
    main()
