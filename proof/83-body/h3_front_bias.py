"""One-camera diagnostics for lens assumptions and colour-to-relief leakage.

The XYZ-predicted lens is an internal consistency check. The fixed camera
and all publication scores are untouched. A small bend centred on a dark
spot is a reason for caution, not evidence that the skin is indented.
"""
import argparse

import numpy as np
from PIL import Image
from scipy import ndimage

from h3_front_observe import angle, unit, distribution, interior, HERE, RUN, read, encode, atomic
from h3_front_resolution import resize, register, original, MIRROR
from h3_phase_audit import (full, local, normals, pointmap, window_z, PIN as FIELDS)
from h3 import digest

PIN=HERE/"front-bias.json"


def fit_lens(xyz,core,*,perspective=True):
    """Fit u = fx X/Z + ox and v = fy Y/Z + oy. Never use normal targets."""
    if xyz.shape!=core.shape+(3,) or core.dtype!=bool or core.sum()<16:
        raise ValueError("Check calibration support")
    y,x=np.nonzero(core)
    u,v,z=xyz[core].astype(float).T
    if not np.isfinite([u,v,z]).all() or np.any(z<=0):
        raise ValueError("Expected finite positive-away points")
    axes=[]
    for t,target in ((u,x),(v,y)):
        features=t/z if perspective else t
        if np.ptp(features)<1.e-8:
            raise ValueError("Insufficient spread for lens")
        a=np.column_stack([features,np.ones(len(x))])
        fit=np.linalg.lstsq(a,target,rcond=None)[0]
        for _ in range(3):
            w=(1+((a@fit-target)/1.5)**2)**(-.25)
            fit=np.linalg.lstsq(a*w[:,None],target*w,rcond=None)[0]
        if fit[0]<=0:
            raise ValueError("Unexpected axis")
        axes.append(fit)
    return np.array(axes)


def residual_pixels(xyz,lens,held,*,perspective=True):
    y,x=np.nonzero(held)
    points=xyz[held].astype(float)
    uv=points[:,:2]
    if perspective:
        uv=uv/points[:,2:]
    errors=uv*lens[:,0]+lens[:,1]-np.column_stack([x,y])
    return np.percentile(np.linalg.norm(errors,axis=1),[50,95]).round(5).tolist()


def predicted_slopes(xyz,n,lens,scale,mask):
    """Express a predicted camera-space tangent as an image-space slope.

    Intersect its plane with the two pinhole ray differentials. Output
    components are proportional to (scale dZ/du, -scale dZ/dv, 1).
    A grazing ray may be ill-conditioned. Do not silently drop it.
    """
    (fx,ox),(fy,oy)=lens
    x_axis,y_axis,z_axis=n[mask].astype(float).T
    y,x=np.nonzero(mask)
    q=xyz[mask][:,2].astype(float)
    dot=z_axis-(x-ox)*x_axis/fx+(y-oy)*y_axis/fy
    return unit(np.column_stack([q*scale*x_axis/fx,q*scale*y_axis/fy,dot]))


def camera(h):
    xyz=pointmap(h)
    v=original().view
    z=xyz[:,:,2].astype(float)
    n=normals(h)
    core=resize(interior(v.valid,8),z.shape)
    y,x=np.indices(z.shape)
    block=h*24//1024
    train=(x//block+y//block)%2==0
    held=core&~train
    pin=fit_lens(xyz,core&train)
    weak=fit_lens(xyz,core&train,perspective=False)
    gain,_=register(z,v)[0]
    scale=-gain*v.camera.scale*h/len(v.z)
    mapped=predicted_slopes(xyz,n,pin,scale,held)
    dy,dx=np.gradient(z)
    measured=unit(np.column_stack([scale*dx[held],-scale*dy[held],np.ones(held.sum())]))
    rows={}
    for name,region in {"all":held,"head":y<h*.21,"feet":y>h*.90}.items():
        ok=region[held]
        rows[name]=dict(parallel=distribution(angle(measured[ok],n[held][ok])),
                        perspective=distribution(angle(measured[ok],mapped[ok])),
                        nonpositive=int((mapped[ok,2]<=0).sum()))
    errors=[residual_pixels(xyz,weak,held,perspective=False),residual_pixels(xyz,pin,held)]
    print(h,errors,[(k,r["parallel"]["median"],r["perspective"]["median"]) for k,r in rows.items()],
          flush=True)
    return dict(block=block,train=int((core&train).sum()),held=int(held.sum()),
                perspective=pin.round(6).tolist(),parallel=weak.round(6).tolist(),
                parallelPx=errors[0],perspectivePx=errors[1],slopes=rows)


def contrast(field,radius):
    """Four sample neighbours compared with the centre. Use inside the crop only."""
    if radius<1 or 2*radius>=min(field.shape[:2]):
        raise ValueError("Check radius")
    return sum(np.roll(field,s*radius,axis=i) for s in (-1,1) for i in [0,1])/4-field


def bend(n,radius=3):
    """Excess divergence over a twice-as-wide chord. Locally linear slopes cancel."""
    if n.ndim!=3 or n.shape[2]!=3 or radius<1:
        raise ValueError("Expected directions")
    def chord(d):
        return sum(sign*(np.roll(n[:,:,axis],-d,axis=1-axis)-
                         np.roll(n[:,:,axis],d,axis=1-axis))
                   for axis,sign in [(0,1),(1,-1)])
    return np.degrees(.5*(chord(radius)-chord(radius*2)/2))


def centres():
    """Choose dark warm local maxima from RGB only. No normal or range selection."""
    box=local.BOXES["head"]
    a,b,c,d=box
    with Image.open(full.SOURCE) as image:
        pixels=image.crop(box).convert("RGB")
    p=np.asarray(pixels.resize((768,1024),Image.Resampling.BOX)).astype(float)
    ring=contrast(p,5)
    y,x=np.indices(p.shape[:2])
    xx,yy=(x+.5)*(c-a)/p.shape[1]+a,(y+.5)*(d-b)/p.shape[0]+b
    area=(xx>2600)&(xx<3030)&(yy>450)&(yy<645)
    score=ring[:,:,1]
    hot=ring[:,:,1]-ring[:,:,0]
    return area&(score>7)&(hot>1)&(score==ndimage.maximum_filter(score,9))


def compare_spots(field,selected):
    y,x=np.nonzero(selected)
    if (field.shape!=selected.shape or selected.dtype!=bool or not len(x)
            or min(x.min(),y.min(),len(field)-1-y.max(),field.shape[1]-1-x.max())<16):
        raise ValueError("Check spots and offsets")
    sample=field[selected]
    nearby=np.hstack([np.roll(field,d,axis=k)[selected] for k in (0,1) for d in (-10,10)])
    def stats(x):
        if not np.isfinite(x).all():
            raise ValueError("Need finite responses")
        return dict(n=len(x),median=round(float(np.median(x)),5),
                    absolute=round(float(np.median(np.abs(x))),5),negative=int((x<0).sum()))
    return dict(centre=stats(sample),nearby=stats(nearby))


def spots():
    box=local.BOXES["head"]
    selected=centres()
    results={}
    for k in ("base","mirror","large","reverse","context"):
        norm=local.array("head",k)
        if k in ("mirror","reverse"):
            norm=norm[:,::-1]*MIRROR
        if k=="context":
            norm=local.in_box(norm,local.expand(box),box,selected.shape)
        norm=unit(resize(norm,selected.shape))
        results[k]=compare_spots(bend(norm),selected)
    for k in ("hf1536pair","hf2048pair","mg2016"):
        norm=full.in_window(full.fields(k)[1],box,selected.shape)
        results[k]=compare_spots(bend(norm),selected)
    # Use this window's actual range alignment, never a nominal mm-per-pixel.
    gain,offset=read(FIELDS)["windows"]["head"]["4"]["fit"]
    z=window_z("head").astype(float)*gain+offset
    raw=compare_spots(-contrast(z,3)*1.e6,selected)
    detrended=compare_spots((.25*contrast(z,6)-contrast(z,3))*1.e6,selected)
    print("Bend",results["base"],"Relief",raw,detrended,flush=True)
    return dict(excess=results,centreUm=raw,residualUm=detrended)


def report():
    if digest(full.SOURCE)!=full.PHOTO or read(FIELDS)["source"]!=full.PHOTO:
        raise ValueError("Restore the same exposure")
    return dict(schema=1,source=full.PHOTO,control=digest(FIELDS),
                lenses={str(k):camera(k) for k in (1024,1536,2048)},spots=spots())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=report()
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Different projection or spot measurements")
        print("Verified",PIN)
    else:
        atomic(RUN/PIN.name,encode(evidence))
