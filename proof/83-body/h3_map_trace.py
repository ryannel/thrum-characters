"""Account for the source of each point on an existing twice-sampled front."""
import numpy as np

from h3_body import read_view, unit
from h3_capture_front import read_front
from h3_front_sections import tile, read, HERE
from h3_map_inputs import checksum, FULL
from h3_map_sources import classify
from h3_sensor_height import ray_height
from depth.turn import complete


def check_interpolation(coarse,view):
    """Reconstruct each contributor independently of the OpenCV resizer.

    At twice the resolution, every pixel has four possible source points,
    offset by one quarter cell. Omitted neighbours have zero influence.
    """
    if view.z.shape!=tuple(2*i for i in coarse.z.shape):
        raise ValueError("Check body scale")
    y,x=np.nonzero(view.valid)
    h,w=coarse.z.shape
    dy,dx=2*(y%2)-1,2*(x%2)-1
    mass=np.zeros(len(y),int)
    z=np.zeros(len(y),float)
    n=np.zeros((len(y),3),float)
    for i,j,base in ((0,0,9),(0,1,3),(1,0,3),(1,1,1)):
        k=(y//2+i*dy).clip(0,h-1),(x//2+j*dx).clip(0,w-1)
        weight=base*coarse.valid[k]
        mass+=weight
        z+=weight*coarse.z[k]
        n+=weight[:,None]*coarse.normal[k]
    if (not len(y) or (mass<8).any() or
            not np.allclose(z/mass,view.z[y,x],rtol=0.,atol=1.e-7) or
            not np.allclose(unit(n),view.normal[y,x],rtol=0.,atol=5.e-7)):
        raise ValueError("Changed body interpolation")
    return int(np.sum(mass<16))


def origins(valid,foreground,mesh,restored):
    """Keep actual nearest-neighbour tie breaking. Only the first solve uses these copies."""
    if (valid.ndim!=2 or not valid.any() or
            any(t.shape!=valid.shape or t.dtype!=bool for t in (valid,foreground,mesh,restored)) or
            ((valid|mesh)&~foreground).any() or (restored&~valid).any()):
        raise ValueError("Check body support")
    ids=complete(np.arange(valid.size).reshape(valid.shape),valid,foreground)
    borrowed=foreground&~valid
    if not valid.ravel()[ids[borrowed]].all():
        raise ValueError("Missing range contributor")
    y,x=np.nonzero(borrowed|restored)
    v,u=np.unravel_index(ids[y,x],valid.shape)
    result=np.column_stack([u,v,restored[y,x],mesh[y,x]])
    dy,dx=v-y,u-x
    counts=dict(borrowed=int(borrowed.sum()),removed=int((borrowed&~mesh).sum()),
                restored=int(restored.sum()),maxDistancePx=round(float(np.hypot(dx,dy).max(initial=0)),5))
    return ids,np.column_stack([x,y]),result,counts


def inspect(study,cache):
    s,v=study.solver,study.view
    base=s.standard
    raw,_,meta=read_view(s.spec)
    before=read_front(s.spec,original=True).view
    with np.load(s.folder/"fields.npz",allow_pickle=False) as arrays:
        z=arrays["pointmap"][...,2]
    _,zero=classify(base.foreground,raw.foreground,raw.normal[...,2],z,base.valid)
    slope=float(meta["depthScale"])
    if (not np.allclose(base.z[base.valid],(zero-z[base.valid])*slope,atol=1.e-7,rtol=0.) or
            (before.valid&~v.valid).any()):
        raise ValueError("Check range sign, offset or eye mask")
    ids,xy,columns,stats=origins(v.valid,v.foreground,study.mask,v.valid&~before.valid)
    stats["partial"]=check_interpolation(base,v)
    normal=ray_height.slopes(v.camera,v.normal,v.z.shape)[0]
    stored=read(HERE/"inputs-checks.json")
    if (stored["mesh"]!=study.receipt["mesh"] or
            checksum(normal.reshape(-1,3)[ids])!=stored["normal"]["support"]["data"] or
            checksum(v.normal)!=stored["normal"]["body"]["data"] or
            checksum(v.z)!=stored["depth"]["body"]["data"] or
            stats["borrowed"]-stats["removed"]!=stored["counts"]["inferred"]):
        raise ValueError("Different copied directions, support or body values")
    trace=tile(cache,v.z.shape,FULL,xy,columns)
    return dict(trace,zero=float(zero),scale=slope,**stats)
