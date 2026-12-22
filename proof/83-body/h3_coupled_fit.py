"""Fit one physical camera to the slopes and two observed ranges on the saved front."""
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import ndimage

from h3_sample_review import digest
from h3_range_balance import repeated_depth, registration_bias
from h3_sensor_height import calibrate
from depth.integration import angular, projective, ray_height
from sculpt.sequence import complete


def regress(depth, normal, mask, scale, center, *, width=.025):
    """Use the two differential plane constraints per valid pixel.

    With p = (-s dz/dx, s dz/dy), and t = (x nx - y ny) / s, a plane
    satisfies (nx, ny) (1-kz) = p (nz-k t). Fit the same k to both axes
    with one robust weight per point. Training never looks at the final mesh.
    """
    if (depth.ndim!=2 or mask.shape!=depth.shape or mask.dtype!=bool or mask.sum()<32
            or normal.shape!=depth.shape+(3,) or np.shape(center)!=(2,) or min(depth.shape)<3
            or not np.isfinite([width,scale,*center]).all() or min(width,scale)<=0):
        raise ValueError("Check calibration measurements")
    gy,gx = np.gradient(depth.astype(float)*scale)
    y,x = np.nonzero(mask)
    nx,ny,nz = normal[mask].astype(float).T
    t = ((x-center[0])*nx-(y-center[1])*ny)/scale
    p = np.column_stack([-gx[mask],gy[mask]])
    n = np.column_stack([nx,ny])
    a = n-p*nz[:,None]
    d = p*t[:,None]-n*depth[mask,None]
    dot = projective.dot(a,d)
    sq = projective.dot(d,d)
    den = 1./(1.+projective.dot(p,p))
    if not np.isfinite(dot).all() or not (sq.sum()>1.e-12):
        raise ValueError("Missing or flat data cannot determine a camera")
    k = 0.
    for _ in range(10):
        residual = a+d*k
        weight = den/np.sqrt(1.+den*projective.dot(residual,residual)/width**2)
        k = -np.sum(weight*dot)/np.sum(weight*sq)
    return float(k)


def estimate(photo, solver):
    reference,base = calibrate(photo,solver,1.)
    camera = reference.view.camera
    view = photo.view
    y,x = np.ogrid[:len(view.z),:view.z.shape[1]]
    core = ndimage.minimum_filter(view.valid,17,mode="constant")
    train = core&((x//96+y//96)%2==0)
    if train.sum()!=base["training"] or (core&~train).sum()!=base["held"]:
        raise ValueError("Different projection split")
    depth = repeated_depth(solver,view)

    def fitted(mask):
        return regress(depth,view.normal,mask,camera.scale,camera.center)
    k = fitted(train)
    amount = k/camera.inverse_distance
    if not 0<amount<=1:
        raise ValueError("Unresolved slope calibration")
    parts = dict(head=y<350,feet=y>=1800,toes=y>=1900,hands=(y>550)&(y<1020)&((x<240)|(x>1124)),
                 trunk=(y>370)&(y<1770)&(x>400)&(x<950))
    diagnostics = {name:dict(count=int(mask.sum()),inverse=round(fitted(mask),7))
                   for name,part in parts.items() for mask in [part&train]}
    def grazing(cam):
        return int((view.valid&ray_height.slopes(cam,view.normal,view.z.shape)[1]).sum())
    return amount,dict(training=base["training"],inverse=round(k,8),parts=diagnostics,
                       provisional=grazing(replace(camera,inverse_distance=k)),full=grazing(camera))


def assemble(view, initial, repeated, *, weight=.5, length=.005, knee=.002, gain=22.):
    """Use the same regular cells as the head stamp. Score both triangles.

    Only the range disagreement, measured over one decoder cycle, can shift
    the repeated anchor. A coherent high frequency feature cancels in that
    difference. Extrapolation carries negligible weight near unmeasured rims.
    """
    cam = view.camera
    fg,m = view.foreground,view.valid
    if not 0<=weight<=1 or not np.isfinite(repeated[m]).all():
        raise ValueError("Missing repeated observation")
    start = ray_height.decode(cam,initial.astype(float)).astype("f")
    original = np.where(m,view.z,start)
    second = np.where(m,repeated,start)
    target = second+weight*registration_bias(original,second,m)
    n = ray_height.slopes(cam,view.normal,m.shape)[0]
    confidence = np.where(m,.1+.9*n[...,2],.001)[fg]
    points = np.column_stack(np.nonzero(fg)[::-1]).astype(float)
    _,i,j,k = angular.cells(fg)
    tri = np.column_stack((i,j,k))
    _,filled = complete(replace(view,z=second))
    source = filled[fg]
    target_normal = source[i]+source[j]+source[k]
    job = projective.objective(points,tri,cam,start[fg],target[fg],original[fg],confidence,
                                target_normal,length=length,gain=gain,knee=knee)
    job.area *= np.where(np.all(m[fg][tri],axis=1),1.,.25)
    return job


def anchor(study, **options):
    view = study.trial.view
    def solve(path):
        repeated = repeated_depth(study.solver,view)
        job = assemble(view,study.initial,repeated,**options)
        q,costs = job.solve(6)
        height = np.zeros_like(view.z)
        height[view.foreground] = ray_height.encode(view.camera,q)
        np.save(path/"range.npy",height,allow_pickle=False)
        return dict(costs=costs,options=options)
    signature = dict(anchor=study.anchor["key"],camera=view.camera.record(),options=options,
                     code=digest(Path(__file__)),planes=digest(Path(projective.__file__)))
    folder,meta = study.cache.stage("Coupled camera planes",signature,solve)
    return np.load(folder/"range.npy",allow_pickle=False),dict(key=folder.name,**meta)
