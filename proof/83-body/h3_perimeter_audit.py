"""Measure the hand outline in the sealed GLBs, including previously excluded rays."""
import argparse

import numpy as np

from h3_perimeter_review import fit,diagonal,control,read,HERE,front,atomic,encode,PIN,LABELS
from h3_tangent_audit import audit as previous, compare, face_geometry, SIZE, crop_camera, raster_camera
from h3_capture_checks import REGIONS, prepare, calibrate
from h3_front_observe import angle
from h3_range_balance import repeated_depth
from sculpt.surface import unit

FILE = "perimeter-checks.json"
MENU = "perimeter-study.json"


def edge_angles(v,hand,field,test):
    """Use identical shared edges, including edges running towards the outline."""
    tri = hand.tri
    center = hand.chart[tri,:2].mean(axis=1)
    first,second = [fit.read(t,center,v.z.shape,hand.box) for t in (field,test.adjusted)]
    valid = (np.linalg.norm(first,axis=1)>.75)&(np.linalg.norm(second,axis=1)>.75)
    boundary = hand.edge[tri].any(axis=1)
    pairs = fit.dihedral.adjacent(tri)
    edges = boundary[pairs].any(axis=1)
    a,b = pairs[edges&valid[pairs].all(axis=1)].T
    if not len(a):
        raise ValueError("No hand outline observations")
    def turn(n):
        return angle(n[a],n[b])
    expected = np.maximum(turn(first),turn(second))
    def measure(mesh,axes):
        faces = hand.ids[tri]
        planes = face_geometry(mesh.xyz,faces)[0]@v.camera.R.T
        clay = unit(axes[faces].mean(axis=1))@v.camera.R.T
        def row(n):
            change = turn(n)-expected
            return dict(large=int((change>5.).sum()),severe=int((change>20.).sum()),
                        p95=round(float(np.percentile(change,95)),5))
        return dict(total=int(edges.sum()),used=len(a),planes=row(planes),clay=row(clay))
    return measure


def held_grid(study,old,hand,data,test):
    """First hits on the wider sensor. Use the same positions across methods.

    The usual interior erodes away the contour. Keep these outline results
    separate. A near-edge prediction can include background.
    """
    v = study.trial.view
    key = "held"+REGIONS[hand.name][0]
    outer = study.plan["jobs"][key]["box"]
    raw = unit(data[key])
    rotation,_ = calibrate(test.whole[0],test.wide,test.mask)
    aligned = raw@rotation.T
    frame = dict(shape=v.z.shape,camera=v.camera.record())
    cam = crop_camera(frame,SIZE,outer,raw.shape[:2])
    w,h = raw.shape[1],raw.shape[0]
    a,b,c,d = hand.box
    i,j,k,l = outer
    y,x = np.indices((h,w))
    u = ((x+.5)*(k-i)/w+i-a)*test.mask.shape[1]/(c-a)
    t = ((y+.5)*(l-j)/h+j-b)*test.mask.shape[0]/(d-b)
    held = ((u//96+t//96)%2==1)
    def hits(mesh):
        return raster_camera(cam,cam.project(mesh.xyz[hand.ids]),hand.tri,w,h)[0]
    index = hits(old)
    edge = hand.edge[hand.tri].any(axis=1)
    selected = (index>=0)&edge[index]&held
    if not selected.any():
        raise ValueError("No wider checks at the contour")
    def measure(mesh):
        ids = hits(mesh)[selected]
        seen = ids>=0
        faces = hand.ids[hand.tri[ids[seen]]]
        n = face_geometry(mesh.xyz,faces)[0]@v.camera.R.T
        def score(field):
            error = angle(n,field[selected][seen])
            return dict(within=int((error<=5.).sum()),severe=int((error>25.).sum()),
                        degrees=np.percentile(error,[50,90]).round(6).tolist())
        return dict(count=len(ids),seen=int(seen.sum()),raw=score(raw),aligned=score(aligned))
    return measure


def audit(study,pin,reserved,old,support,hands):
    check = previous(study,pin)
    v,mask = study.trial.view,study.contact
    mean = repeated_depth(study.solver,v)
    count = int(mask.sum())
    selected = np.zeros(len(old.xyz),bool)
    edge = selected.copy()
    free = selected.copy()
    charts = {}
    folder = study.solver.folder
    with np.load(folder/"samples/samples.npz",allow_pickle=False) as data:
        for hand in hands:
            test = prepare(folder,data,study.plan,hand.name)
            charts[hand.name] = (edge_angles(v,hand,study.fields[hand.name][0],test),
                                 held_grid(study,old,hand,data,test))
            selected[hand.ids] = True
            edge[hand.ids[hand.edge]] = True
            free[hand.ids[hand.allowed]] = True
    block = np.zeros_like(mask)
    block[mask] = selected[:count]
    y,x = np.nonzero(block&v.valid)
    hit0,_,base = v.render(old.xyz,old.faces)
    if not np.array_equal(hit0>=0,mask):
        raise ValueError("Different reference coverage")
    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = check(cache,key,item,row,mesh,marks,hit,height)
        if key not in ("web",*LABELS):
            return stats
        if not np.array_equal(mesh.faces,old.faces) or not np.array_equal(marks,support):
            raise ValueError("Different topology or support")
        moved = np.any(mesh.xyz!=old.xyz,axis=1)
        if (np.any(moved&~(edge if key=="border" else free)) or marks[moved].any() or
                moved[:count][v.valid[mask]].any()):
            raise ValueError("Changed a measured point or an unrelated region")
        movement = abs(mesh.xyz[:,2]-old.xyz[:,2])*1000.
        held = reserved["methods"][key]["boundary"]
        note = dict(edited=int(moved.sum()),edge=int((moved&edge).sum()),pinned=0,
                    maxMm=round(float(movement.max()),6),reserved=held,hands={})
        if key!="web":
            detail = row["diagnostic"]["detail"]
            if detail["edited"]!=note["edited"] or detail["method"]!=key:
                raise ValueError("Different adjustment on export")
            note["pinned"] = sum(d["pinned"] for d in detail["hands"].values())
        axes = mesh.axes()
        for name,(pairs,wide) in charts.items():
            note["hands"][name] = dict(steps=pairs(mesh,axes),wide=wide(mesh))
        n = face_geometry(mesh.xyz,mesh.faces[hit[y,x]])[0]@v.camera.R.T
        ok = angle(n,v.normal[y,x])<=5.
        first = abs(height[y,x].astype(float)-v.z[y,x])<=.001
        repeated = abs(height[y,x].astype(float)-mean[y,x])<=.001
        note["rays"] = dict(count=len(y),normal=int(ok.sum()),depth=int(first.sum()),
                            repeat=int(repeated.sum()),both=int((first&ok).sum()),
                            common=int((first&repeated&ok).sum()))
        error = abs(height[mask&v.valid].astype(float)-base[mask&v.valid])
        if error.max()>2.e-6:
            raise ValueError("A measured first hit shifted")
        note["maxUm"] = round(float(error.max()*1.e6),6)
        stats["outline"] = note
        print(key,note["edited"],note["rays"],note["maxUm"],flush=True)
        return stats
    return inspect,dict.fromkeys(LABELS,edge)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = diagonal.experiment()
    pin = read(base/PIN)
    _,old,support = control(study,"web","web")
    hands = fit.region(study,old,support)
    inspect,inferred = audit(study,pin,read(base/"perimeter-reserve.json"),old,support,hands)
    result,paper = compare(pin,study=study,refined=("cycle","corner","linear","tangent","web",*LABELS),
                           adjacent=inspect,inferred=inferred)
    for name in LABELS:
        ref,trial = (result["fans"][k] for k in ("web",name))
        if (trial["outline"]["edge"]!=result["geometry"][name]["moved"] or
                result["folds"][name]!=result["folds"]["web"] or trial["blend"]!=ref["blend"]):
            raise ValueError("A protected local observation changed")
    if args.check:
        if result!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Different outline audit")
    else:
        atomic(front.DEST/FILE,encode(result))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
