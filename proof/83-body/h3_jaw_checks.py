"""Audit the unchanged photo, original GLBs, far vertices and independent jaw reading."""
import argparse
import numpy as np

from h3 import SIZE
from h3_sample_review import read, read_build, BANK, HERE, front, atomic, encode, Cache
from h3_sample_audit import sealed
from h3_jaw_review import experiment, PIN
from h3_jaw_fit import inputs
from h3_capture_checks import prepare
from h3_transfer_audit import direction_score
from h3_front_observe import angle
from depth.rays import face_geometry
from depth.section import raster_camera
from raster import raster

FILE = "jaw-checks.json"


def audit(report):
    study = experiment()
    if (study.pin["report"]!=report["baseline"] or study.pin["samples"]!=report["samples"]
            or study.pin["source"]!=report["source"]):
        raise ValueError("Check prior fit, source and samples")
    v = study.trial.view
    book = read_build(BANK,report["report"])["front"]
    depth,_,_,curve = inputs(study)
    with np.load(study.solver.folder/"samples/samples.npz",allow_pickle=False) as arrays:
        t = prepare(study.solver.folder,arrays,study.plan,"head")
    y,x = np.nonzero(v.valid)
    keep = (x>curve.start-24)&(x<curve.end+24)&(curve.distance(x,y)<10)
    y,x = y[keep],x[keep]
    a,b,c,d = t.box
    w = v.z.shape[1]
    scale = SIZE[0]/w
    u0,v0 = np.indices(t.core.shape)[::-1]
    xh = ((u0+.5)*(c-a)/t.mask.shape[1]+a)/scale-.5
    yh = ((v0+.5)*(d-b)/t.mask.shape[0]+b)/scale-.5
    region = t.core&(curve.distance(xh,yh)<10)
    if not len(x) or not region.any():
        raise ValueError("No control samples around the jaw")
    wide = v.camera.resample(scale*t.mask.shape[1]/(c-a),(a*t.mask.shape[1]/(c-a),b*t.mask.shape[0]/(d-b)))
    native = v.camera.resample(scale)
    results = {}
    for key in ("paired","continuous","strip","follow"):
        item = book["methods"][key]
        row,mesh,support = front.restore(item)
        if row["glb"]!=report["methods"][key]["mesh"]:
            raise ValueError("Changed exported mesh")
        mask = raster(native.project(mesh.xyz),mesh.faces,*SIZE)[0]>=0
        if key=="paired":
            baseline,reference,marks = mask,mesh,support
            projected = v.camera.project(reference.xyz)
            behind = curve.distance(*projected[:,:2].T)>=14
        n = len(reference.xyz)
        if (not np.array_equal(mesh.xyz[:n][behind],reference.xyz[behind]) or
                not np.array_equal(marks,support[:n]) or support[n:].any()):
            raise ValueError("Changed fixed exterior or support")
        delta = np.argwhere(baseline!=mask)
        if len(delta):
            raise ValueError(f"{len(delta)} changed silhouette pixels at {delta[:8]}")
        hit,_,height = v.render(mesh.xyz,mesh.faces)
        if not np.array_equal(hit>=0,study.contact):
            raise ValueError("Different front chart")
        axes = face_geometry(mesh.xyz,mesh.faces)[0]
        ar = angle(axes[hit[y,x]],v.normal[y,x])
        dz = np.abs(v.z[y,x]-height[y,x])*1.e3
        dz4 = np.abs(depth[y,x]-height[y,x])*1.e3
        index,_,_ = raster_camera(wide,wide.project(mesh.xyz),mesh.faces,*t.mask.shape[::-1])
        seen = index>=0
        pred = np.zeros((*seen.shape,3))
        pred[seen] = axes[index[seen]]
        geometry = {}
        if key in ("strip","follow"):
            info = row["diagnostic"]["detail"]
            added = mesh.xyz[n:]
            gap = (added[::2,2]-added[1::2,2])*1.e3
            if (not (gap>0).all() or len(added)!=info["new"]
                    or np.percentile(gap,[0,50,100]).round(5).tolist()!=info["gapMm"]):
                raise ValueError("Invalid exported connector")
            last = info["strip"]
            cx,cy = v.camera.project(mesh.xyz)[mesh.faces[-last:]].mean(axis=1)[:,:2].T
            slope = curve.curve.deriv()(cx)
            k = v.camera.inverse_distance/v.camera.scale
            ox,oy = v.camera.center
            expected = np.column_stack([-slope,-np.ones_like(cx),k*((cy-oy)-slope*(cx-ox))])
            turn = angle(axes[-last:],expected/np.linalg.norm(expected,axis=1)[:,None])
            geometry = dict(gapMm=info["gapMm"],inferred=len(added),triangles=last,
                            tangentDegrees=np.percentile(turn,[50,95,100]).round(5).tolist())
        # Include the entire blend and the first ring outside it.
        y1,x1 = np.nonzero(v.valid)
        use = curve.distance(x1,y1)<16
        y1,x1 = y1[use],x1[use]
        err = angle(axes[hit[y1,x1]],v.normal[y1,x1])
        axial = np.abs(v.z[y1,x1]-height[y1,x1])*1.e3
        ring = dict(points=len(x1),both=int(((err<=5)&(axial<=1)).sum()),
                    normal=int((err<=5).sum()),depth=int((axial<=1).sum()),
                    depthOver5=int((axial>5).sum()),angleOver25=int((err>25).sum()))
        results[key] = dict(mesh=row["glb"],outsideChanges=0,nativeChanges=0,points=len(x),extended=ring,
            depth=int((dz<=1).sum()),normal=int((ar<=5).sum()),both=int(((dz<=1)&(ar<=5)).sum()),
            triple=int(((dz<=1)&(ar<=5)&(dz4<=1)).sum()),worstMm=round(float(dz.max()),4),
            depthOver5=int((dz>5).sum()),angleOver25=int((ar>25).sum()),
            raw=direction_score(pred,t.wide,region,seen),
            aligned=direction_score(pred,t.adjusted,region,seen),**geometry)
    xx = .5*(curve.start+curve.end)
    point = [(xx+.5)/w-.5,(float(curve.curve(xx))+.5)/len(v.z)-.5]
    return dict(report=report["report"],radius=10,point=point,curve=curve.record(),nativePixels=int(np.prod(SIZE)),
                fixedVertices=int(behind.sum()),methods=results)


def publish(pin, result):
    """Attach the verified jaw readings to a copy of the exact comparison."""
    book = read_build(BANK,pin["report"])
    table = book["front"]
    if (pin["report"]!=result["report"] or pin["source"]!=table["sensors"]["source"]
            or pin["choice"]!=table["choice"] or set(pin["methods"])!=set(table["methods"])):
        raise ValueError("Check front and audited report")
    methods = {}
    for key,item in pin["methods"].items():
        if (table["balance"][key]["mesh"]!=item["mesh"]
                or table["methods"][key]["build"]!=item["build"]
                or key in result["methods"] and result["methods"][key]["mesh"]!=item["mesh"]):
            raise ValueError("Changed audited export")
        methods[key] = dict(build=item["build"],mesh=item["mesh"])
    report = sealed(Cache(BANK,False),dict(book,front=dict(table,jaw=result)))
    return dict(pin,report=report,methods=methods)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    pin = read(base/PIN)
    result = audit(pin)
    summary = publish(pin,result)
    if args.check:
        if result!=read(base/FILE) or summary!=read(base/"jaw-study.json"):
            raise ValueError("Changed geometry or controls around the jaw")
    else:
        atomic(base/FILE,encode(result))
        atomic(base/"jaw-study.json",encode(summary))
    for k,r in result["methods"].items():
        print(k,r["points"],r["normal"],r["both"],r["angleOver25"],r["aligned"]["within5"])
