"""Audit the reloaded jaw, retaining all original scores and a separate head check."""
import argparse
from types import SimpleNamespace
import numpy as np

from h3_front_limits import (current, read, HERE, front, atomic, encode, SIZE,
                             face_geometry)
from h3_capture_checks import prepare
from h3_chin_audit import scan, evidence, angle
from h3_jaw_fit import inputs, at, REGIONS
from h3_edge_detail import read as sample, unit
from h3_banks_review import PIN, LABELS, fit, read_build, BANK
from h3_front_sections import tile, Cache, HOME

FILE = "banks-local.json"


def align(x,y,raw,reference,zone):
    """Fit one scale, one origin and two tilt terms with robust residual weights."""
    if (raw.shape!=x.shape or y.shape!=raw.shape or zone.shape!=raw.shape or
            reference.shape!=raw.shape or zone.dtype!=bool or zone.sum()<100 or
            not np.isfinite(raw[zone]).all() or not np.isfinite(reference[zone]).all()):
        raise ValueError("Check the range registration area")
    design = np.stack((np.ones(x.shape),raw.astype(float),x/1000.,y/1000.),axis=-1)
    A,b = design[zone],reference[zone]
    w = np.ones(len(A))
    for _ in range(6):
        params,_,rank,_ = np.linalg.lstsq(A*w[:,None],b*w,rcond=None)
        if rank!=4:
            raise ValueError("Unconstrained head registration")
        w = np.minimum(.002/np.maximum(np.abs(A@params-b),1.e-7),1.)**.5
    if params[1]>=0:
        raise ValueError("Head point map and axial height must run in opposite directions")
    return design@params,params


def spread_mm(a):
    if not len(a) or not np.isfinite(a).all():
        raise ValueError("Missing range samples")
    return dict(count=len(a),mm=np.percentile(abs(a.astype(float))*1.e3,
                                              [50,95,100]).round(6).tolist())


def head_range(s,ctrl,curve,mean):
    """Use only the calibrated photograph. Keep extrapolation and occlusion separate."""
    raw = s.solver.data["pointmap"+REGIONS["head"][0]][:,:,2]
    h,w = s.mask.shape
    a,b,c,d = ctrl.box
    yi,xi = np.mgrid[int(b*h/SIZE[1]):int(d*h/SIZE[1]),int(a*w/SIZE[0]):int(c*w/SIZE[0])]
    u = ((xi+.5)*SIZE[0]/w-a)*raw.shape[1]/(c-a)-.5
    v = ((yi+.5)*SIZE[1]/h-b)*raw.shape[0]/(d-b)-.5
    valid = (u>=0)&(u<raw.shape[1]-1)&(v>=0)&(v<raw.shape[0]-1)
    lookup = np.zeros_like(valid)
    lookup[valid] = ctrl.local_mask[np.rint(v[valid]).astype(int),np.rint(u[valid]).astype(int)]
    z = at(raw,xi,yi,shape=s.mask.shape,box=ctrl.box)
    usable = s.view.valid[yi,xi]&s.mask[yi,xi]&lookup&np.isfinite(z)&(z>0.)
    dist = curve.distance(xi,yi)
    clear = usable&(dist>9)&(dist<45)&(xi>curve.start-15)&(xi<curve.end+11)
    odd = ((xi//12+yi//12)%2)>0
    controls,estimates = {},{}
    for k,train in (("local",clear),("larger",usable&(dist>10.)),("even",clear&~odd)):
        result,params = align(xi,yi,z,mean[yi,xi],train)
        estimates[k] = np.full(s.mask.shape,np.nan)
        estimates[k][yi[usable],xi[usable]] = result[usable]
        controls[k] = dict(parameters=params.tolist(),train=int(train.sum()),
                           other=spread_mm((result-mean[yi,xi])[clear&odd]))
    source = np.full(s.mask.shape,np.nan)
    source[yi[usable],xi[usable]] = z[usable]
    return estimates,controls,source


def region_check(s,prior):
    s.trial = SimpleNamespace(view=s.view)
    mean,tight,box,curve = inputs(s)
    with np.load(s.solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        ctrl = prepare(s.solver.folder,data,s.plan,"head")
    estimates,calibration,source = head_range(s,ctrl,curve,mean)
    area = np.zeros_like(s.mask)
    y,x = np.nonzero(s.mask&s.view.valid)
    area[y,x] = curve.distance(x,y)<6.
    y,x = np.nonzero(area)
    head = estimates["local"]
    trace = scan(s.view,curve,tight,ctrl)
    held = evidence(s.view,ctrl,curve)
    ref = read(HERE/"jaw-fit.json")["methods"]["follow"]
    row,old,_ = front.restore(ref)
    span = len(old.xyz)-row["diagnostic"]["detail"]["new"],len(old.xyz)
    a,b = span
    bridge = ((s.mesh.faces>=a)&(s.mesh.faces<b)).all(axis=1)
    if bridge.sum()!=b-a-2 or ctrl.box!=box:
        raise ValueError("Check jaw edge and camera")
    chart = s.view.camera.project(s.mesh.xyz)
    distance = curve.distance(*chart[:,:2].T)
    valid = np.isfinite(head)&area
    probes = np.column_stack([x,y])
    directions = unit(sample(tight,probes,s.mask.shape,box))
    wider = unit(sample(ctrl.adjusted,probes,s.mask.shape,box))
    original = s.view.normal[y,x]
    records,outputs = {},{}
    for key in ("joint",*LABELS):
        row,mesh,flags = front.restore(prior["methods"][key])
        if (row["glb"]!=prior["balance"][key]["mesh"] or
                not np.array_equal(s.support,flags) or not np.array_equal(mesh.faces,s.mesh.faces)
                or not np.array_equal(s.mesh.prior,mesh.prior) or
                not np.array_equal(s.mesh.xyz[distance>=6],mesh.xyz[distance>=6])):
            raise ValueError("A local fit changed topology, labelled support or another area")
        hit,_,z = s.view.render(mesh.xyz,mesh.faces)
        if not np.array_equal(hit>=0,s.mask) or bridge[hit[area]].any():
            raise ValueError("A reading fell on a missing or inferred side")
        actual = face_geometry(mesh.xyz,mesh.faces)[0][hit[y,x]]@s.view.camera.R.T
        n = angle(actual,original)
        first = abs(z[y,x]-s.view.z[y,x])
        repeated = abs(z[y,x]-mean[y,x])
        difference = z-s.z
        step = z[area]-head[area]
        readings = np.isfinite(step)
        records[key] = dict(mesh=row["glb"],movement=spread_mm(difference[area]),
            close=spread_mm(step[readings]),source=spread_mm(first),mean=spread_mm(repeated),
            firstLarge=int((first>.020).sum()),meanLarge=int((repeated>.020).sum()),
            near=int(((n<=5.)&(first<=.001)&(repeated<=.001)).sum()),
            severe=int((n>25).sum()),direction=int((n<=5).sum()),
            wider=held(mesh,bridge),trace=trace(mesh,bridge))
        outputs[key] = z[area].astype(float)
    pick = outputs["banks"]
    prior_z = s.view.z[area]
    severe = abs(pick-prior_z)>.020
    checks = {}
    for key,local in estimates.items():
        idx = severe&np.isfinite(local[area])
        checks[key] = {name:spread_mm((z-local[area])[idx]) for name,z in outputs.items()}
    at_worst = int(abs(pick-prior_z).argmax())
    pixel = x[at_worst],y[at_worst]
    probe = dict(xy=[int(u) for u in pixel],
                 photo=[int((u+.5)*w/n) for u,w,n in zip(pixel,SIZE,area.shape[::-1],strict=True)],
                 original=float(prior_z[at_worst]),mean=float(mean[area][at_worst]),
                 raw=float(source[area][at_worst]),head=float(head[area][at_worst]),
                 heights={k:float(v[at_worst]) for k,v in outputs.items()})
    if not np.isfinite([probe["head"],probe["raw"]]).all():
        raise ValueError("Worst jaw ray missing a head check")
    cols = np.column_stack([np.rint(outputs["joint"]*1.e6),
        *(np.rint((outputs[k]-outputs["joint"])*1.e6) for k in ("boundedbanks","banks")),
        np.rint(np.nan_to_num(source[area])*1.e6),np.rint(np.nan_to_num(head[area])*1.e6),
        valid[area].astype(int),angle(directions,wider)*100,
        angle(original,directions)*100,angle(original,wider)*100,
        np.rint(pick*1.e6),np.rint(mean[area].astype(float)*1.e6)])
    if not np.isfinite(cols).all():
        raise ValueError("Invalid probe readings")
    table = tile(Cache(HOME,False),s.mask.shape,[0,0,*SIZE],probes,np.rint(cols).astype(np.int32))
    return dict(observed=len(y),support=int(valid.sum()),checks=checks,registration=calibration,
                worst=probe,methods=records,table=table,curve=curve.record())


def run(pin):
    table = read_build(BANK,pin["report"])["front"]
    s = current("joint")
    if (s.receipt["photo"]!=pin["source"] or s.receipt["samples"]!=pin["samples"] or
            s.receipt["camera"]!=table["optics"]["camera"] or pin["choice"]!="banks"):
        raise ValueError("Not the same front")
    return dict(source=s.receipt,export=pin["report"],jaw=region_check(s,table))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    result = run(read(base/PIN))
    if args.check:
        if result!=read(base/FILE):
            raise ValueError("Different jaw check")
    else:
        atomic(base/FILE,encode(result))
    print("Neck sample",result["jaw"]["worst"])
