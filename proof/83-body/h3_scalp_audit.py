"""Audit crown turns, neighbouring planes, shading and range after GLB export."""
import argparse

import numpy as np

from h3_scalp_review import fit, diagonal, control, read, HERE, front, atomic, encode, PIN, LABELS
from h3_tangent_audit import audit as previous, compare
from h3_broad_audit import agreement
from h3_grazing_audit import inspect_pairs
from h3_front_observe import angle

FILE = "scalp-checks.json"
MENU = "scalp-study.json"


def tests(study,p):
    """The wider head and extra full-frame fields stay out of this local solve."""
    from h3_capture_checks import prepare
    v = study.trial.view
    cam = v.camera
    folder = study.solver.folder
    with np.load(folder/"samples/samples.npz",allow_pickle=False) as data:
        test = prepare(folder,data,study.plan,"head")
    xy = p.chart[p.tri,:2].mean(axis=1)
    x,y = ((xy-cam.center)*cam.inverse_distance/cam.scale).T
    wide = fit.unit(fit.read(test.adjusted,xy,v.z.shape,test.box))
    unaligned = fit.unit(fit.read(test.wide,xy,v.z.shape,test.box))
    dense = fit.unit(fit.read(study.solver.data["normal1536"],xy,v.z.shape))
    incidence = dense[:,2]-x*dense[:,0]+y*dense[:,1]
    near = p.edge[p.tri].any(axis=1)
    density = dict(count=int(near.sum()),back=int(np.sum(near&(incidence<=0.))),
                   grazing=int(np.sum(near&(incidence>0.)&(incidence<=.01))))
    pairs = fit.dihedral.adjacent(p.tri)
    shared = pairs[near[pairs].any(axis=1)]
    def measure(points,axes):
        surface = fit.face_geometry(points,p.tri)[0]@cam.R.T
        clay = fit.unit(axes[p.tri].mean(1))@cam.R.T
        def matches(field):
            return int((angle(surface[near],field[near])<=5.).sum())
        def excursion(step):
            chain = fit.rim.stride(p.chain,len(points),step)
            deviation = fit.rim.offsets(p.chart[:,:2],chain)@points
            mm = 1000.*np.linalg.norm(deviation,axis=1)
            return np.percentile(mm,[50,90,100]).round(6).tolist()
        return dict(density=density,whole=matches(p.raw),dense=matches(dense),
                    crop=matches(p.crop),wide=matches(wide),rawWide=matches(unaligned),
                    faces=inspect_pairs(p.crop,wide,surface,shared),
                    clay=inspect_pairs(p.crop,wide,clay,shared),
                    nearestMm=excursion(1),spanMm=excursion(3))
    return measure


def audit(study,pin,reserve):
    check = previous(study,pin)
    _,old,support = control(study,"opening","opening")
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
        raise ValueError("Missing selected crown measurement")
    inherited = read(HERE/"opening-checks.json")["geometry"]["opening"]["moved"]

    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = check(cache,key,item,row,mesh,marks,hit,height)
        if key not in ("opening",*LABELS):
            return stats
        if not np.array_equal(mesh.faces,old.faces) or not np.array_equal(marks,support):
            raise ValueError("Changed triangles or measured support")
        moved = np.any(mesh.xyz!=old.xyz,axis=1)
        allowed = np.zeros_like(moved)
        if key!="opening":
            allowed[p.vertices] = fit.movable(p)
            detail = row["diagnostic"]["detail"]
            if detail["moved"]!=moved.sum() or detail["method"]!=key:
                raise ValueError("Different adjustment on export")
        if (moved&~allowed).any() or (hit[y,x]<0).any():
            raise ValueError("Changed a fixed vertex or lost a measured crown sample")
        for field in ("eyes","spots"):
            if pin["methods"][key][field]!=pin["methods"]["opening"][field]:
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
                    held=held["crown"],free=held["free"],left=held["left"],right=held["right"],
                    **measure(points,mesh.axes()[p.vertices]))
        stats["scalp"] = note
        print(key,note["sharp"],note["faces"]["large"],note["clay"]["large"],
              note["held"]["both"],rays["firstMm"],flush=True)
        return stats
    return inspect,dict.fromkeys(("opening",*LABELS),inferred)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = diagonal.experiment()
    pin = read(base/PIN)
    inspect,inferred = audit(study,pin,read(base/"scalp-reserve.json"))
    result,paper = compare(pin,study=study,refined=("cycle","corner","linear","tangent","opening",*LABELS),
                           adjacent=inspect,inferred=inferred)
    original = read(HERE/"opening-checks.json")["geometry"]["opening"]
    for key in ("opening",*LABELS):
        edge = result["fans"][key]["scalp"]["edge"]
        if result["geometry"][key]!=dict(original,moved=original["moved"]+edge):
            raise ValueError("Changed native silhouette or open banks")
        if result["folds"][key]!=result["folds"]["opening"]:
            raise ValueError("An unrelated hand fold changed")
    if args.check:
        if result!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Different crown audit")
    else:
        atomic(front.DEST/FILE,encode(result))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
