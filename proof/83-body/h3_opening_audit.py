"""Audit open 3D turns, neighbouring planes, shading and range after GLB export."""
import argparse

import numpy as np

from h3_opening_review import fit, diagonal, control, read, HERE, front, atomic, encode, PIN, LABELS
from h3_tangent_audit import audit as previous, compare
from h3_broad_audit import agreement
from h3_grazing_audit import inspect_pairs
from h3_front_observe import angle

FILE = "opening-checks.json"
MENU = "opening-study.json"


def tests(study,p):
    """Use a separate torso crop and dense full frame, including the open rim."""
    v = study.trial.view
    cam = v.camera
    folder = study.solver.folder
    box = read(folder/"fields.json")["regions"]["_crop"]["box"]
    xy = p.chart[p.tri,:2].mean(axis=1)
    x,y = ((xy-cam.center)*cam.inverse_distance/cam.scale).T
    with np.load(folder/"fields.npz",allow_pickle=False) as data:
        crop = fit.read(data["normal_crop"],xy,v.z.shape,box)
    dense = fit.read(study.solver.data["normal1536"],xy,v.z.shape)
    valid = (np.linalg.norm(crop,axis=1)>.9)&p.stable&p.active[p.tri].all(axis=1)
    crop,dense = map(fit.unit,(crop,dense))
    incidence = dense[:,2]-x*dense[:,0]+y*dense[:,1]
    edge = p.outer[p.tri].any(axis=1)
    density = dict(count=int(edge.sum()),back=int(np.sum(edge&(incidence<=0.))),
                   grazing=int(np.sum(edge&(incidence>0.)&(incidence<=.01))))
    pairs = fit.dihedral.adjacent(p.tri)
    steep = valid&(p.raw[:,2]<.55)
    flank = valid&(p.distance[p.tri].min(axis=1)<=3.)
    def measure(points,axes):
        surface = fit.face_geometry(points,p.tri)[0]@cam.R.T
        clay = fit.unit(axes[p.tri].mean(1))@cam.R.T
        def region(active):
            shared = pairs[active[pairs].all(axis=1)]
            def matches(field):
                return int((angle(surface[active],field[active])<=5.).sum())
            return dict(count=int(active.sum()),whole=matches(p.raw),dense=matches(dense),
                        crop=matches(crop),faces=inspect_pairs(p.raw,crop,surface,shared),
                        clay=inspect_pairs(p.raw,crop,clay,shared))
        screen = xy[:,0]<v.z.shape[1]/2.
        return dict(density=density,steep=region(steep),flank=region(flank),
                    left=region(flank&screen),right=region(flank&~screen))
    return measure


def audit(study,pin,reserve):
    check = previous(study,pin)
    _,old,support = control(study,"patch","headrange")
    _,base,_ = control(study,"web","web")
    inferred = np.any(old.xyz!=base.xyz,axis=1)
    del base
    v = study.trial.view
    p = fit.region(study,old,support)
    inferred[p.vertices[p.active&p.outer]] = True
    measure = tests(study,p)
    selected = p.active&p.observed
    x,y = np.rint(p.chart[selected,:2]).astype(int).T
    if not v.valid[y,x].all():
        raise ValueError("Missing selected arm measurement")
    inherited = read(HERE/"patch-checks.json")["geometry"]["headrange"]["moved"]

    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = check(cache,key,item,row,mesh,marks,hit,height)
        if key not in ("headrange",*LABELS):
            return stats
        if not np.array_equal(mesh.faces,old.faces) or not np.array_equal(marks,support):
            raise ValueError("Changed triangles or measured support")
        moved = np.any(mesh.xyz!=old.xyz,axis=1)
        allowed = np.zeros_like(moved)
        if key!="headrange":
            allowed[p.vertices] = fit.movable(p,fit.METHODS[key][2])[0]
            detail = row["diagnostic"]["detail"]
            if detail["moved"]!=moved.sum() or detail["method"]!=key:
                raise ValueError("Different adjustment on export")
        if (moved&~allowed).any() or (hit[y,x]<0).any():
            raise ValueError("Changed a fixed vertex or lost a measured arm sample")
        for field in ("regions","eyes","spots"):
            if pin["methods"][key][field]!=pin["methods"]["headrange"][field]:
                raise ValueError("A distant detail changed")
        points = mesh.xyz[p.vertices]
        u,_ = fit.contour.directions(points[p.chain])
        turns = angle(u[:,0],u[:,1])
        n = fit.face_geometry(mesh.xyz,mesh.faces[hit[y,x]])[0]@v.camera.R.T
        pred = height[y,x].astype(float)
        rays = agreement(pred-v.z[y,x],pred-p.mean[selected],angle(n,v.normal[y,x]))
        changed = moved[p.vertices]&p.outer
        held = reserve["methods"][key]
        shift = abs(points[p.active,2]-old.xyz[p.vertices[p.active],2])*1000.
        note = dict(edited=int(moved.sum()),edge=int(changed.sum()),inherited=inherited,
                    shiftMm=np.percentile(shift,[50,95,99,100]).round(6).tolist(),
                    count=len(turns),sharp=int((turns>25.).sum()),
                    turns=np.percentile(turns,[50,90,100]).round(6).tolist(),rays=rays,
                    held=held["disputed"],arms=held["arms"],**measure(points,mesh.axes()[p.vertices]))
        stats["opening"] = note
        print(key,note["sharp"],note["flank"]["faces"]["large"],note["flank"]["clay"]["large"],
              note["held"]["both"],rays["firstMm"],flush=True)
        return stats
    return inspect,dict.fromkeys(("headrange",*LABELS),inferred)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = diagonal.experiment()
    pin = read(base/PIN)
    inspect,inferred = audit(study,pin,read(base/"opening-reserve.json"))
    result,paper = compare(pin,study=study,refined=("cycle","corner","linear","tangent","headrange",*LABELS),
                           adjacent=inspect,inferred=inferred)
    original = read(HERE/"patch-checks.json")["geometry"]["headrange"]
    for key in ("headrange",*LABELS):
        edge = result["fans"][key]["opening"]["edge"]
        if result["geometry"][key]!=dict(original,moved=original["moved"]+edge):
            raise ValueError("Changed native silhouette or open banks")
        if result["folds"][key]!=result["folds"]["headrange"]:
            raise ValueError("An unrelated hand fold changed")
    if args.check:
        if result!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Different arm opening audit")
    else:
        atomic(front.DEST/FILE,encode(result))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
