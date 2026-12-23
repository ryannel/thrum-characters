"""Scan along the jaw curve as well as across it after GLB export."""
import argparse

import numpy as np

from h3_chin_review import fit,diagonal,control,read,HERE,front,atomic,encode,PIN,LABELS,span
from h3_front_observe import angle
from h3_tangent_audit import (audit as previous, compare, prepare, SIZE, face_geometry, crop_camera,
                              raster_camera)
from sculpt.surface import Surface


FILE = "chin-checks.json"
MENU = "chin-study.json"


def turns(field):
    """Changes along each individual trace. Never bridge two rows."""
    if field.ndim!=3 or field.shape[-1]!=3 or field.shape[1]<2:
        raise ValueError("Check parallel traces")
    return angle(field[:,:-1].reshape(-1,3),field[:,1:].reshape(-1,3))


def stats(actual,tight,wide):
    extra = turns(actual)-np.maximum(turns(tight),turns(wide))
    error = angle(actual.reshape(-1,3),wide.reshape(-1,3))
    return dict(pairs=len(extra),large=int((extra>5.).sum()),p95=round(float(np.percentile(extra,95)),5),
                count=len(error),within=int((error<=5.).sum()))


def scan(v,curve,tight,test):
    """Use one set of pixel centres for all surfaces, clear of the hidden strip."""
    scale = 16
    x0,x1 = curve.start,curve.end
    x = np.arange((x0+4)*scale,(x1-4)*scale,scale//4)
    u = (x+.5)/scale-.5
    level = curve.curve(u)
    pitch = np.sqrt(1.+curve.curve.deriv()(u)**2)
    offsets = np.array([-2.,-1.,-.5,-.25,.25,.5,1.,2.])
    y = np.rint((level+pitch*offsets[:,None]+.5)*scale-.5).astype(int)
    top,bottom = int(y.min()//scale)-2,int(y.max()//scale)+3
    camera = v.camera.resample(scale,(x0*scale,top*scale))
    pixels = np.stack(np.broadcast_arrays(u,(y+.5)/scale-.5),axis=-1).reshape(-1,2)
    i,j = x-x0*scale,y-top*scale
    def read_at(field):
        vec = fit.read(field,pixels,v.z.shape,test.box)
        if not (np.linalg.norm(vec,axis=1)>.75).all():
            raise ValueError("Missing direction beside the jaw")
        return fit.unit(vec).reshape(*y.shape,3)
    one,two = read_at(tight),read_at(test.adjusted)
    def score(patch,bridge):
        hit,bc,_ = raster_camera(camera,camera.project(patch.xyz),patch.faces,
                                 (x1-x0)*scale,(bottom-top)*scale)
        index = hit[j,i].ravel()
        if (index<0).any() or bridge[index].any():
            raise ValueError("A trace crossed into an inferred or missing surface")
        faces = patch.faces[index]
        planes = face_geometry(patch.xyz,faces)[0].reshape(*y.shape,3)
        w = bc[j,i].reshape(-1,2)
        barycentric = np.column_stack((1.-w.sum(axis=1),w))
        smooth = fit.unit(np.einsum("ni,nij->nj",barycentric,patch.axes()[faces]))
        return dict(planes=stats(planes,one,two),clay=stats(smooth.reshape(*y.shape,3),one,two))
    return score


def evidence(v,test,curve):
    cam = crop_camera(dict(shape=v.z.shape,camera=v.camera.record()),SIZE,test.box,test.mask.shape)
    y,x = np.nonzero(test.inner)
    # Map crop rays to the whole-frame chart at any common depth.
    flat = cam.unproject(np.column_stack((x,y,np.zeros(len(y)))))
    u,w = v.camera.project(flat)[:,:2].T
    take = ((curve.distance(u,w)<3.)&(u>curve.start+3)&(u<curve.end-4)&
            (np.abs(curve.signed(u,w))>.12))
    x,y = x[take],y[take]
    def score(model,bridge):
        hit,_,_ = raster_camera(cam,cam.project(model.xyz),model.faces,*test.mask.shape[::-1])
        subset = hit[y,x]
        if (subset<0).any() or bridge[subset].any():
            raise ValueError("Missing held observation beside the jaw")
        directions = face_geometry(model.xyz,model.faces[subset])[0]
        offset = angle(directions,test.adjusted[y,x])
        return dict(count=len(x),within=int((offset<=5.).sum()),median=round(float(np.median(offset)),5),
                    p95=round(float(np.percentile(offset,95)),5))
    return score

def audit(study,pin):
    check = previous(study,pin)
    _,broad,support = control(study,"neck","adaptive")
    a,b = span(study)
    v = study.trial.view
    mean,tight,_,curve = fit.inputs(study)
    with np.load(study.solver.folder/"samples/samples.npz",allow_pickle=False) as raw:
        test = prepare(study.solver.folder,raw,study.plan,"head")
    trace = scan(v,curve,tight,test)
    held = evidence(v,test,curve)
    u,w = v.camera.project(broad.xyz)[:,:2].T
    fixed = curve.distance(u,w)>=5.
    count = len(broad.xyz)
    y,x = np.nonzero(study.contact&v.valid)
    selected = curve.distance(x,y)<10.
    y,x = y[selected],x[selected]
    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = check(cache,key,item,row,mesh,marks,hit,height)
        if key not in ("adaptive",*LABELS):
            return stats
        if (not np.array_equal(marks[:count],support) or marks[count:].any() or
                not np.array_equal(mesh.xyz[:count][fixed],broad.xyz[fixed])):
            raise ValueError("Geometry changed outside the jaw")
        if key=="divided" and not np.array_equal(mesh.xyz[:count],broad.xyz):
            raise ValueError("A subdivision moved the input")
        chart = v.camera.project(mesh.xyz)
        near = curve.distance(*chart[:,:2].T)<8.
        ids,inv = np.unique(mesh.faces[near[mesh.faces].any(axis=1)],return_inverse=True)
        tri = inv.reshape(-1,3)
        patch = Surface(mesh.xyz[ids],tri,mesh.prior[ids])
        strip = ((ids[tri]>=a)&(ids[tri]<b)).all(axis=1)
        if int(strip.sum())!=b-a-2:
            raise ValueError("The connector changed")
        notes = trace(patch,strip)
        notes["held"] = held(patch,strip)
        direction = face_geometry(mesh.xyz,mesh.faces[hit[y,x]])[0]
        normal = angle(direction,v.normal[y,x])<=5.
        depth = np.abs(height[y,x].astype(float)-v.z[y,x])<=.001
        repeat = np.abs(height[y,x].astype(float)-mean[y,x])<=.001
        tests = dict(depth=depth,repeat=repeat,normal=normal,both=depth&normal,common=depth&repeat&normal)
        notes["rays"] = dict(count=len(y),**{k:int(t.sum()) for k,t in tests.items()})
        notes["added"] = len(mesh.xyz)-count
        if key!="adaptive":
            detail = row["diagnostic"]["detail"]
            if notes["added"]!=detail["added"] or detail["method"]!=key:
                raise ValueError("Different adjustment on export")
            shift = np.abs(mesh.xyz[:count,2]-broad.xyz[:,2])
            measured = shift[:int(study.contact.sum())][v.valid[study.contact]]
            notes["maxMeasuredMm"] = round(float(measured.max()*1000),6)
        stats["chin"] = notes
        return stats
    return inspect


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = diagonal.experiment()
    pin = read(base/PIN)
    measurements,paper = compare(pin,study=study,refined=("cycle","corner","linear","tangent","adaptive",*LABELS),
                                 adjacent=audit(study,pin))
    for k in LABELS:
        ref = measurements["fans"]["adaptive"]["blend"]
        new = measurements["fans"][k]["blend"]
        if any(ref[j]!=new[j] for j in ("hand0","hand1","foot0","foot1")) or new["head"]["nose"]!=ref["head"]["nose"]:
            raise ValueError("Unrelated feature changed")
    if args.check:
        if measurements!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Different chin audit")
    else:
        atomic(front.DEST/FILE,encode(measurements))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
