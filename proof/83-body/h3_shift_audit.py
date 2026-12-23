"""Audit the reloaded broad displacement and its controls on both sampling grids."""
import argparse

import numpy as np
from scipy import ndimage

from h3_shift_review import fit, diagonal, control, read, HERE, front, atomic, encode, PIN, LABELS
from h3_tangent_audit import audit as previous, compare
from h3_front_limits import areas, partition
from h3_balance_checks import ripple
from h3_capture_checks import prepare
from h3_front_observe import angle
from h3_patch_controls import fixture, disagreement
from h3_web_audit import wider
from h3_front_crops import review
from h3_front_sections import publish
from h3_sample_review import Cache, BANK

FILE = "shift-checks.json"
MENU = "shift-study.json"


def reference(case,truth):
    y,x = np.indices(truth.shape)
    core = case["envelope"]>=1.
    def score(z):
        u = np.arange(30,115)
        j = np.rint(61.+3.*np.cos(u/27.)).astype(int)
        ridge = z[j,u]-.5*(z[j+5,u]+z[j-5,u])
        e = (z-truth)*1.e6
        return dict(errorUm=np.percentile(abs(e[core]),[50,95,100]).round(4).tolist(),
                    ridgeUm=round(float(np.median(ridge)*1.e6),4),
                    phaseUm=round(float(2.*abs(np.mean((e*np.exp(.25j*np.pi*(x+y)))[core]))),6))
    result = dict(truth=score(truth),start=score(case["z"]))
    for label,options in fit.METHODS.items():
        ids,z,_ = fit.range_shift.fit(**case,options=options)
        out = case["z"].copy()
        out.ravel()[ids] = z
        result[label] = score(out)
    return result


def audit(study,pin,reserve,*,extensions=(),whole=(),patch=None):
    local = () if patch is None else tuple(patch["keys"])
    check = previous(study,pin)
    _,old,support = control(study,"scalp","scalp")
    _,base,_ = control(study,"web","web")
    inferred = np.any(old.xyz!=base.xyz,axis=1)
    if local:
        inferred |= np.any(patch["mesh"].xyz!=base.xyz,axis=1)&~support.astype(bool)
    del base
    v,mask = study.trial.view,study.contact
    inputs = fit.region(study,old)
    free = ndimage.map_coordinates(inputs["envelope"],inputs["chart"][:,:2].T[::-1],
                                   order=1,mode="constant")>0.
    inherited = read(HERE/"scalp-checks.json")["geometry"]["scalp"]
    if whole:
        _,parent_mesh,_ = control(study,"profile","hinges")
        parent_planes = fit.face_geometry(parent_mesh.xyz,parent_mesh.faces)[0]@v.camera.R.T
        movable = np.ones(len(parent_mesh.xyz),bool)
        movable[fit.pinned.boundary(parent_mesh.faces,len(movable))] = False
        movable[:mask.sum()] &= v.valid[mask]
    if local:
        source,select = patch["mesh"], patch["allow"]
        if select.dtype!=bool or select.shape!=(len(source.xyz),) or not select.any():
            raise ValueError("Check permitted patch")
        origin_planes = fit.face_geometry(source.xyz,source.faces)[0]@v.camera.R.T
    if extensions or whole or local:
        _,anchor,_ = control(study,"shift","guardedshift")
        fixed = fit.pinned.boundary(anchor.faces,len(anchor.xyz))
        anchor_planes = fit.face_geometry(anchor.xyz,anchor.faces)[0]@v.camera.R.T
        anchor_hit,_,_ = v.render(anchor.xyz,anchor.faces)
        prior = angle(anchor_planes[anchor_hit[mask&v.valid]],v.normal[mask&v.valid])
        h,w = mask.shape
        xy = (inputs["chart"][:,:2]+.5)*[fit.SIZE[0]/w,fit.SIZE[1]/h]
        zones = {}
        for name,(_,_,(a,b,c,d)) in study.fields.items():
            zones[name] = (xy[:,0]>a)&(xy[:,1]>b)&(xy[:,0]<c)&(xy[:,1]<d)
    with np.load(study.solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        second = {k:wider(study,k,data,prepare(study.solver.folder,data,study.plan,k))
                  for k in study.fields}
    seen = mask&v.valid
    cam = v.camera
    crops = review(study,Cache(BANK,False))
    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = check(cache,key,item,row,mesh,marks,hit,height)
        planes = fit.face_geometry(mesh.xyz,mesh.faces)[0]@cam.R.T
        stats["crops"] = crops(item,mesh,planes)
        if key not in ("scalp",*LABELS,*extensions,*whole,*local):
            return stats
        if not np.array_equal(mesh.faces,old.faces) or not np.array_equal(marks,support):
            raise ValueError("Changed triangles or measured support")
        parent,permitted,original = old,free,inputs["planes"]
        if key in local:
            parent,original,permitted = source,origin_planes,select
        elif key in whole:
            parent,original,permitted = parent_mesh,parent_planes,movable
        elif key in extensions:
            parent,original = anchor,anchor_planes
            parts = row["diagnostic"]["detail"]["regions"]
            if set(parts)!=(set(zones) if key in ("allspan","headguard") else set(zones)-{"head"}):
                raise ValueError("Check detail regions")
            permitted = np.logical_or.reduce([zones[part] for part in parts])
            permitted[fixed] = False
        moved = np.any(mesh.xyz!=parent.xyz,axis=1)
        if (moved&~permitted).any() or (key!="scalp" and
                                       row["diagnostic"]["detail"]["moved"]!=moved.sum()):
            raise ValueError("A displacement reached the protected outline")
        errors = np.zeros_like(v.z)
        cos = np.einsum("ij,ij->i",planes[hit[seen]],v.normal[seen])
        errors[seen] = np.degrees(np.arccos(cos.clip(-1.,1.)))
        a,b = height-v.z,height-inputs["repeated"]
        parts = {k:partition(a,b,errors,seen&area,v.valid&area)
                 for k,area in areas(mask.shape,study.fields)}
        if (parts["all"]["success"]!=pin["methods"][key]["allThree"][0] or
                parts["all"]["repeat"]!=stats["repeat"][0]):
            raise ValueError("Inconsistent range or direction measurement")
        if key in extensions or key in whole or key in local:
            current = angle(planes[hit[seen]],v.normal[seen])
            stats["profiles"] = dict(parent="guardedshift",severe=int((current>25.).sum()),
                newSevere=int(((current>25.)&(prior<=25.)).sum()),
                resolved=int(((current<=25.)&(prior>25.)).sum()),
                meanDeg=round(float(current.mean()),6),
                largestDeg=round(float(current.max()),6))
        tilt = angle(original,planes)
        dist = abs(mesh.xyz[permitted,2]-parent.xyz[permitted,2])*1000.
        held = reserve[key]
        second_grid = {k:f(mesh) for k,f in second.items()}
        stats["shift"] = dict(edited=int(moved.sum()),inherited=inherited["moved"],
            parts=parts,held=held["surface"]["blocks"],wide=second_grid,
            tiltDeg=np.percentile(tilt,[50,95,99,100]).round(6).tolist(),
            shiftMm=np.percentile(dist,[50,95,99,100]).round(6).tolist(),band=ripple(height,seen))
        if key in local:
            stats["shift"]["rimChange"] = int(moved[fixed].sum())
        print(key,parts["all"]["success"],held["surface"]["blocks"]["both"],
              second_grid["head"]["repeated"]["within2"],flush=True)
        return stats
    allow = dict.fromkeys(("scalp",*LABELS,*extensions,*whole),inferred)
    if local:
        allow.update(dict.fromkeys(local,inferred|(select&~support.astype(bool))))
    return inspect,allow


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = diagonal.experiment()
    pin = read(base/PIN)
    inspect,inferred = audit(study,pin,read(base/"shift-reserve.json"))
    result,paper = compare(pin,study=study,refined=("cycle","corner","linear","tangent","scalp",*LABELS),
                           adjacent=inspect,inferred=inferred)
    original = read(HERE/"scalp-checks.json")["geometry"]["scalp"]
    for key in ("scalp",*LABELS):
        if result["geometry"][key]!=original:
            raise ValueError("Changed native silhouette or open banks")
    result["controls"] = dict(plane=reference(*fixture(0.)),portrait=reference(*fixture()),
                              falsePeak=reference(*disagreement()))
    paper = publish(paper)
    if args.check:
        if result!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Different broad displacement audit")
    else:
        atomic(front.DEST/FILE,encode(result))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
