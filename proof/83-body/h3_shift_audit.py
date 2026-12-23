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


def audit(study,pin,reserve):
    check = previous(study,pin)
    _,old,support = control(study,"scalp","scalp")
    _,base,_ = control(study,"web","web")
    inferred = np.any(old.xyz!=base.xyz,axis=1)
    del base
    v,mask = study.trial.view,study.contact
    inputs = fit.region(study,old)
    free = ndimage.map_coordinates(inputs["envelope"],inputs["chart"][:,:2].T[::-1],
                                   order=1,mode="constant")>0.
    inherited = read(HERE/"scalp-checks.json")["geometry"]["scalp"]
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
        if key not in ("scalp",*LABELS):
            return stats
        if not np.array_equal(mesh.faces,old.faces) or not np.array_equal(marks,support):
            raise ValueError("Changed triangles or measured support")
        moved = np.any(mesh.xyz!=old.xyz,axis=1)
        if (moved&~free).any() or (key!="scalp" and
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
        tilt = angle(inputs["planes"],planes)
        dist = abs(mesh.xyz[free,2]-old.xyz[free,2])*1000.
        held = reserve[key]
        second_grid = {k:f(mesh) for k,f in second.items()}
        stats["shift"] = dict(edited=int(moved.sum()),inherited=inherited["moved"],
            parts=parts,held=held["surface"]["blocks"],wide=second_grid,
            tiltDeg=np.percentile(tilt,[50,95,99,100]).round(6).tolist(),
            shiftMm=np.percentile(dist,[50,95,99,100]).round(6).tolist(),band=ripple(height,seen))
        print(key,parts["all"]["success"],held["surface"]["blocks"]["both"],
              second_grid["head"]["repeated"]["within2"],flush=True)
        return stats
    return inspect,dict.fromkeys(("scalp",*LABELS),inferred)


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
