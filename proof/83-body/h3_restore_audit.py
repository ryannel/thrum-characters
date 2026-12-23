"""Audit previously excluded body samples without reclassifying the original check."""
import argparse
from pathlib import Path
import tempfile

import numpy as np

import h3_restore_fit as fit
from h3_front_limits import current,partition,read,front,HERE,encode,atomic,Surface
from h3_front_observe import angle
from h3_hollow import rays,repeated_depth
from h3_map_sources import window
from h3_capture_checks import prepare,calibrate
from h3_review_detail import REGIONS,crop_camera
from h3 import digest,SIZE
from depth.rays import face_geometry
from depth.section import raster_camera

FILE = "restore-checks.json"


def groups(s):
    y,x = np.ogrid[:s.z.shape[0],:s.z.shape[1]]
    # Fixed before comparing alternatives. Include the two reported sites.
    return dict(all=s.missing,border=s.category==3,steep=s.category==4,
                jaw=s.missing&(x>296)&(x<384)&(y>145)&(y<179),
                side=s.missing&(x>217)&(x<273)&(y>215)&(y<305))


def scores(e):
    if not len(e):
        raise ValueError("No direction check")
    return dict(within=int((e<=5.).sum()),severe=int((e>25.).sum()),
                degrees=np.percentile(e,[50,90,100]).round(5).tolist(),mean=round(float(e.mean()),6))


def native(study,p,mesh):
    sensor = p.sensor
    cam = sensor.camera
    hit,_,height = raster_camera(cam,cam.project(mesh.xyz),mesh.faces,*sensor.z.shape[::-1])
    seen = (hit>=0)&sensor.missing
    if not np.array_equal(seen,p.use):
        raise ValueError("Changed original body intersections")
    face = hit[seen]
    actual = face_geometry(mesh.xyz,mesh.faces[face])[0]@cam.R.T
    degrees = np.zeros_like(height)
    degrees[seen] = angle(actual,sensor.normal[seen])
    a,b = (height-r for r in (sensor.z,sensor.mean))
    windows = groups(sensor)
    windows["overlap"] = seen & (abs(sensor.z-sensor.mean)<=.002)
    windows["incompatible"] = seen & ~windows["overlap"]
    bary=fit.observations.barycentric(p.xy[p.faces[p.location]],p.pixels)
    sample,which,_=fit.observations.touching(p.faces,p.location,bary)
    n=face_geometry(mesh.xyz,p.indices[p.faces[which]])[0]@cam.R.T
    changes=angle(n,sensor.normal[seen][sample])
    worst=np.zeros(int(seen.sum()))
    np.maximum.at(worst,sample,changes)
    first,second=np.abs(a[seen])<=.001,np.abs(b[seen])<=.001
    tied=dict(points=int((np.bincount(sample)>1).sum()),directions=scores(worst),
              both=int((first&second).sum()),joint=int((first&second&(worst<=5.)).sum()))
    windows.update({k:window(a.shape,box)&sensor.missing for k,(_,_,box) in study.fields.items()})
    rows = {}
    for key,m in windows.items():
        on = m&seen
        q = partition(a,b,degrees,on,m)
        rows[key] = dict(q,angle=scores(degrees[on]),
            depth=[int((np.abs(r[on])<=.001).sum()) for r in (a,b)],
            distanceMm=[np.percentile(np.abs(r[on])*1000.,[50,90,100]).round(5).tolist() for r in (a,b)])
    marks = {}
    for x,y in ((342,172),(252,270)):
        if not seen[y,x]:
            raise ValueError("No original mark")
        marks[str(x)+","+str(y)] = dict(deg=round(float(degrees[y,x]),5),
            firstMm=round(1000.*float(a[y,x]),5),repeatMm=round(1000.*float(b[y,x]),5),
            facing=round(float(sensor.sight[y,x]),6),z=round(float(sensor.normal[y,x,2]),6))
    return dict(groups=rows,marks=marks,tied=tied)


def direction_checks(study,p,*,outline=None):
    """Use other sensor centres in the same part of the photo with fixed support."""
    v=study.view
    model=study.mesh
    ids=p.indices
    tri=p.faces
    incident=p.free[tri].any(axis=1)
    frame=dict(shape=v.z.shape,camera=v.camera.record())

    def against(normal,box,*,test=None):
        h,w=normal.shape[:2]
        camera = crop_camera(frame,SIZE,box,(h,w))
        def index(mesh):
            return raster_camera(camera,camera.project(mesh.xyz[ids]),tri,w,h)[0]
        before = index(model)
        active = (before>=0)&incident[before]
        if test is not None:
            # Alternate 96-pixel blocks stayed outside the direction calibration.
            y,x = np.ogrid[:h,:w]
            a,b,c,d = box
            i,j,k,l = test.box
            u = ((x+.5)*(c-a)/w+a-i)*test.mask.shape[1]/(k-i)
            t = ((y+.5)*(d-b)/h+b-j)*test.mask.shape[0]/(l-j)
            active &= (u>=0)&(u<test.mask.shape[1])&(t>=0)&(t<test.mask.shape[0])&((u//96+t//96)%2==1)
        if not active.any():
            raise ValueError("No other sensor centres")
        raw = fit.unit(normal[active].astype(float))
        aligned = raw
        if test is not None:
            turn,_ = calibrate(test.whole[0],test.wide,test.mask)
            aligned = raw@turn.T
        if outline is not None:
            # At the projected sensor centre, independent of the fit.
            y,x=np.nonzero(active)
            a,b,c,d=box
            inside=outline[b+((y+.5)*(d-b)/h).astype(int),a+((x+.5)*(c-a)/w).astype(int)]>=128
            baseline = face_geometry(model.xyz[ids],tri[before[active]])[0]@v.camera.R.T
            original = angle(baseline,aligned)
        def measure(mesh):
            hit = index(mesh)[active]
            seen = hit>=0
            axes = face_geometry(mesh.xyz[ids],tri[hit[seen]])[0]@v.camera.R.T
            after = angle(axes,aligned[seen])
            result = dict(count=len(hit),missing=int((~seen).sum()),
                        raw=scores(angle(axes,raw[seen])),aligned=scores(after))
            if outline is not None:
                result["inside"]=int(inside.sum())
                result["missInside"]=int((inside&~seen).sum())
                result["missOutside"]=int((~inside&~seen).sum())
                result["sameBefore"] = scores(original[seen])
                result["improved"] = int((after+1.e-4<original[seen]).sum())
                result["worse"] = int((after>original[seen]+1.e-4).sum())
            return result
        return measure

    folder=study.solver.folder
    checks = {"denser":against(study.solver.data["normal1536"],[0,0,*SIZE])}
    with np.load(folder/"samples/samples.npz",allow_pickle=False) as data:
        for name,(suffix,_) in REGIONS.items():
            test=prepare(folder,data,study.plan,name)
            job="held"+suffix
            checks[name]=against(data[job],study.plan["jobs"][job]["box"],test=test)
    with np.load(folder/"fields.npz",allow_pickle=False) as data:
        box=read(folder/"fields.json")["regions"]["_crop"]["box"]
        checks["torso"]=against(data["normal_crop"],box)
    return checks


def jumps(p,mesh):
    """Track new abrupt turns on the neighbouring planes and the shaded clay."""
    a,b=fit.dihedral.adjacent(p.faces).T
    active=p.free[p.faces].any(axis=1)
    keep=active[a]|active[b]
    a,b=a[keep],b[keep]
    faces=p.indices[p.faces]
    n = face_geometry(mesh.xyz,faces)[0]@p.camera.R.T
    smooth = fit.unit(mesh.axes()[faces].mean(axis=1))@p.camera.R.T
    def measure(v):
        e=angle(v[a],v[b])
        return dict(over5=int((e>5.).sum()),over20=int((e>20.).sum()),
                    turnDeg=np.percentile(e,[50,90,99,100]).round(5).tolist())
    return dict(count=len(a),planes=measure(n),clay=measure(smooth))


def audit(*,options=None,save=False):
    st=current("hinges")
    v,m=st.view,st.mesh
    p=fit.region(v,st.mask,m,st.support,st.solver,st.fields)
    checks=direction_checks(st,p)
    mean=repeated_depth(st.solver,v)
    root=front.DEST/"restore"
    root.mkdir(exist_ok=True,parents=True)
    s=p.sensor
    steep=s.category==4
    incidence=dict(over16=int((s.sight[steep]>.16).sum()),forward=int((s.sight[steep]>0.).sum()),
                   active=int(p.free[p.faces[p.location]].any(axis=1).sum()),free=int(p.free.sum()))
    rows={}
    def measure(name,mesh,notes,token):
        quality=rays(v,mesh,st.mask,mean)
        if quality!=st.quality:
            raise ValueError("Changed original measurements in "+name)
        tests={k:fn(mesh) for k,fn in checks.items()}
        result=native(st,p,mesh)
        angles=jumps(p,mesh)
        rows[name] = dict(result,extra=tests,turns=angles,geometry=notes,mesh=token)
        group=result["groups"]["all"]
        print(name,"first / repeat / both",group["first"],group["repeat"],group["success"],
              "angle",group["angle"]["within"],"severe",group["angle"]["severe"],
              "all adjacent",result["tied"]["directions"]["within"],result["tied"]["joint"],
              "turns",angles["planes"]["over5"],angles["clay"]["over5"],
              "checks",*[t["aligned"]["within"] for t in tests.values()],flush=True)
    measure("hinges",m,{},st.receipt["mesh"])
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for name in options or (*fit.TRIALS,*fit.SEPARATE):
            mesh,notes=fit.solve(m,st.support,p,name)
            path=Path(tmp)/(name+".glb")
            mesh.export(path,st.support)
            mesh,marks=Surface.reload(path)
            if (not np.array_equal(m.faces,mesh.faces) or not np.array_equal(marks,st.support)
                    or not np.array_equal(m.prior,mesh.prior)):
                raise ValueError("Changed connectivity or support")
            token=digest(path)+".glb"
            measure(name,mesh,notes,token)
            if save:
                atomic(root/token,path.read_bytes())
    return dict(schema=1,**st.receipt,incidence=incidence,methods=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--save",action="store_true",help="Keep a private GLB for each control")
    args=cli.parse_args()
    measured=audit(save=args.save)
    if args.check:
        if measured!=read(HERE/FILE):
            raise ValueError("Different recovered measurements")
    else:
        atomic(front.DEST/FILE,encode(measured))
