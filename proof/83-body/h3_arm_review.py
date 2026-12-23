"""Check both sides of the visible arm contour before inferring an occlusion."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

import h3_arm_fit as fit
from h3_grazing_review import diagonal,control,read,HERE,front,atomic,encode,digest
from h3_jaw_fit import at
from h3_front_observe import angle
from h3_edge_audit import SIZE,raster,face_geometry
from h3_sample_review import read_build,BANK,Cache
from h3_sample_audit import sealed

PIN = "arm-fit.json"
LABELS = {
    "continuous": ("Joined surface", "Move the same narrow strips along camera rays. Keep the two sides connected."),
    "separate": ("Separate edges", "Allow each side of the visible contour its own depth. Turn the mesh to check the gap and the ridges behind it."),
}


def measures(view, mesh, marks, domain, data, torso, reference, native):
    hit,_,height = view.render(mesh.xyz,mesh.faces)
    if not np.array_equal(hit>=0,domain):
        raise ValueError("Changed original coverage")
    before,support = reference
    if not np.array_equal(marks[:len(support)],support) or marks[len(support):].any():
        raise ValueError("Changed evidence labels")
    n = len(before.xyz)
    u,v = view.camera.project(before.xyz)[:,:2].T
    band = np.zeros(n,dtype=bool)
    report = {}
    y,x = np.nonzero(domain&view.valid)
    for name,(track,explanation) in zip(("left","right"),data[3],strict=True):
        band |= track.distance(u,v)<14.001
        selected = track.distance(x,y)<3.
        i,j = x[selected],y[selected]
        raw,box = torso
        crop = fit.unit(at(raw,i,j,shape=domain.shape,box=box).reshape(-1,3))
        normal = face_geometry(mesh.xyz,mesh.faces[hit[j,i]])[0]@view.camera.R.T
        whole = angle(normal,view.normal[j,i])
        other = angle(normal,crop)
        original = np.abs(height[j,i]-view.z[j,i])*1000.
        repeat = np.abs(height[j,i]-data[0][j,i])*1000.
        def score(error,tolerance):
            return dict(median=round(float(np.median(error)),5),p95=round(float(np.percentile(error,95)),5),
                        within=int((error<=tolerance).sum()))
        report[name] = dict(explanation,count=len(i),source=score(whole,5.),crop=score(other,5.),
                            original=score(original,1.),repeat=score(repeat,1.),
                            both=int(((whole<=5.)&(original<=1.)).sum()))
    if not np.array_equal(mesh.xyz[:n][~band],before.xyz[~band]):
        raise ValueError("Different geometry outside the junctions")
    camera,stencil = native
    raw = raster(camera.project(mesh.xyz),mesh.faces,*SIZE)[0]>=0
    report.update(added=len(mesh.xyz)-n,nativeChanges=int(np.sum(raw!=stencil)),
                  moved=int(np.sum(np.any(mesh.xyz[:n]!=before.xyz,axis=1))))
    return report


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"grazing","protect")
    data = fit.fields(study)
    # This is a separate experiment. It does not replace the first hollow.
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {"protect":anchor}
    code = [Path(__file__),*[Path(t.__file__) for t in
            (fit,fit.fold,fit.bank,fit.dihedral,fit.projective)],
            HERE/"h3_grazing_fit.py", HERE/"h3_front_folds.py",HERE/"h3_colour.py"]
    sig = dict(control=anchor["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,data,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    result = study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"protect")
    view = study.trial.view
    camera = view.camera.resample(SIZE[0]/view.z.shape[1])
    native = (camera,raster(camera.project(mesh.xyz),mesh.faces,*SIZE)[0]>=0)
    folder = study.solver.folder
    with np.load(folder/"fields.npz",allow_pickle=False) as raw:
        torso = raw["normal_crop"],read(folder/"fields.json")["regions"]["_crop"]["box"]
    book = read_build(BANK,result["report"])
    methods = book["front"]["methods"]
    check = {}
    for key in extra:
        row,sheet,support = front.restore(methods[key])
        local = measures(view,sheet,support,study.contact,data,torso,(mesh,marks),native)
        if key in LABELS:
            local["solve"] = row["diagnostic"]["detail"]
        check[key] = local
        print(key,local["nativeChanges"],"native changes",flush=True)
    if any(v["nativeChanges"] for v in check.values()):
        raise ValueError("A split changed the native outline")
    report = sealed(Cache(BANK,False),dict(book,front=dict(book["front"],overlap=check)))
    return dict(result,report=report,overlap=check)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different arm comparisons")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=separate&before=1&versus=protect")
