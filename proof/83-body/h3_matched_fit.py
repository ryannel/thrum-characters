"""Change only the path between the same four predictions and the saved front grid."""
import argparse
from dataclasses import replace
import numpy as np

import h3_sample_audit as audit
from h3_sample_review import (start, front, fit, read_build, read_front, read, HERE,
                              HOME, BANK, Cache, HEIGHT, frames_for, digest)
from h3_drive_residual import lift
from h3_front_branch import verify_geometry
from h3_relief_check import compare_height
from depth.rays import face_geometry

LABEL = ("Matched grid", "Supported turns with the four readings registered to the original grid "
         "before increasing resolution. Keep the same depth mask and normal predictions.")


def solve_with(solver):
    """Reuse the original body and detail fits, including their support and edge weights."""
    def solve(photo, method):
        if method != "matched" or hasattr(solver, "initial"):
            raise ValueError("Expected a fresh matched-grid fit")
        view = photo.view
        raw, (k,b) = solver.average
        low = (fit.resize(raw,solver.standard.z.shape).astype(float)*k+b).astype("f")
        z = lift(low,solver.standard,view)
        values,n = fit.complete(replace(view,z=z))
        solver.initial = fit.transfer.body(view,values,n)
        model,support,z,details = solver.solve(photo,"confirm")
        details.update(method=method)
        return model,support,z,details
    return solve


def readback(item,photo,solver):
    row,mesh,_ = front.restore(item)
    v = photo.view
    if row["frames"][0]["job"] != solver.spec["job"]:
        raise ValueError("Different capture")
    field = np.load(HOME/"work"/row["solver"]/"field.npy",allow_pickle=False)
    topology,projection = verify_geometry(v,mesh,field)
    if topology != row["stats"]["topology"] or projection != row["diagnostic"]["chart"]:
        raise ValueError("Reloaded camera or topology changed")
    raw,(k,b) = solver.average
    low = (fit.resize(raw,solver.standard.z.shape).astype(float)*k+b).astype("f")
    matched = lift(low,solver.standard,v)
    direct = (fit.resize(raw,v.z.shape).astype(float)*k+b).astype("f")
    height = compare_height(v,mesh,direct)
    height["matched"] = compare_height(v,mesh,matched)["offset"]
    if height["original"]["within1"] != item["depth"][0] or height["missing"]:
        raise ValueError("Different hits")
    hit,_,z = v.render(mesh.xyz,mesh.faces)
    normals = face_geometry(mesh.xyz,mesh.faces)[0] @ v.camera.R.T
    seen = normals[hit[v.valid]]
    pair = dict(distance=z[v.valid].astype(float),target=v.z[v.valid].astype(float), normals=seen)
    return dict(build=item["build"],mesh=row["glb"],height=height,outline=item["outline"],
                triangles=item["triangles"],normal5=item["normal"][0],normal25=item["normal"][-1],
                bendMetres=round(row["stats"]["bends"]["metres"],5)), pair


def delta(a,b,mask):
    if not np.array_equal(a["target"],b["target"]) or mask.sum() != len(a["distance"]):
        raise ValueError("The original depth field must stay fixed")
    shift = np.abs(a["distance"]-b["distance"])
    rotation = np.degrees(np.arccos(np.clip((a["normals"]*b["normals"]).sum(axis=1),-1.,1.)))
    def count(row, threshold):
        return int((row > threshold).sum())
    def worst(row):
        y,x = np.nonzero(mask)
        i = row.argmax()
        return [int(x[i]),int(y[i])]
    return dict(samples=len(shift),move1=count(shift,.001),move5=count(shift,.005),
                turn5=count(rotation,5.),turn25=count(rotation,25.),
                maxMoveMm=round(1000*float(shift.max()),4), maxTurn=round(float(rotation.max()),4),
                grid=list(mask.shape[::-1]), maxMoveXY=worst(shift), maxTurnXY=worst(rotation))


def run():
    previous = read(HERE/"feather-samples.json")
    book = read_build(BANK,previous["report"])
    base = book["front"]
    solver,pins,evidence,token,plan = start("feather")
    if (previous["archive"] != evidence["view"] or previous["samples"] != token or
            previous["input"] != plan["image"] or base["samples"] != token):
        raise ValueError("Check saved measurements and camera")
    photo = read_front(solver.spec)
    cache = Cache(HOME,False)
    frame = dict(frames_for(cache,[photo],HEIGHT)[0],used=True)
    deps = dict(samples=token, code={name:digest(HERE/name) for name in
                  ("h3_capture_fit.py","h3_drive_residual.py","h3_front_observe.py","h3_local.py","h3_matched_fit.py")})
    methods = {k:base["methods"][k] for k in ("previous","joint","confirm")}
    wider = {k:base["wider"][k] for k in methods}
    new = front.build(cache,photo,frame,pins,evidence,"matched",previous["archive"],
                      trial=dict(description=LABEL,dependencies=deps),solver=solve_with(solver))
    methods["matched"] = new
    with np.load(solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        tests = {k:audit.controls.prepare(solver.folder,data,plan,k) for k in audit.detail.REGIONS}
    wider["matched"] = audit.score(cache,new,tests,photo,True)
    check,before = readback(methods["confirm"],photo,solver)
    result,after = readback(new,photo,solver)
    for k in ("triangles","outline"):
        if result[k] != check[k]:
            raise ValueError("Expected identical outline and triangle count")
    for item,k in ((check,"confirm"),(result,"matched")):
        item["regions"] = {name:{field:r[field] for field in ("count","missing","raw","aligned","tilt")}
                           for name,r in wider[k]["regions"].items()}
    package = dict(book,front=dict(base,methods=methods,order=list(methods),wider=wider))
    key = audit.sealed(Cache(BANK,False),package)
    return dict(schema=1,source=previous["input"],samples=token,archive=previous["report"],
                report=key,confirm=check,matched=result,difference=delta(before,after,photo.view.valid))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args=cli.parse_args()
    measured=run()
    if args.check:
        if measured != read(HERE/"matched-fit.json"):
            raise ValueError("Changed fit or controls")
    else:
        audit.atomic(front.DEST/"matched-fit.json",audit.encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=matched&before=1&versus=confirm")
    print(measured["difference"])
