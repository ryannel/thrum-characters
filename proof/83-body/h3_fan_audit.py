"""Audit every incident plane, alongside the unchanged first-hit measurements."""
import argparse

import cv2
import numpy as np

from h3_fan_review import experiment, basis, PIN, LABELS, fit, read, HERE, front, atomic, encode
from h3_balance_checks import bands
from h3_edge_audit import compare, sealed, face_geometry, read_build, HOME

FILE = "fan-checks.json"
MENU = "fan-study.json"


def angular_bins(cosines):
    degree = np.degrees(np.arccos(cosines.clip(-1.,1.))).astype("f")
    return front.quality.bins(degree,front.quality.NORMAL)[0]


def envelope(v, mesh, hit, domain):
    """Use exactly the rays with a hit, with one observed vertex per chart point."""
    fit.registered(v.camera,mesh.xyz,domain)
    seen = domain&v.valid
    ids = np.flatnonzero(v.valid[domain])
    if not np.array_equal(domain,hit>=0) or not (mesh.faces[hit[seen]]==ids[:,None]).any(axis=1).all():
        raise ValueError("First hit must be incident on the measured vertex")
    target = np.zeros_like(mesh.xyz)
    target[ids] = v.normal[seen]
    normal = face_geometry(mesh.xyz,mesh.faces)[0] @ v.camera.R.T
    low,high = fit.fan.bounds(mesh.faces,target,normal)
    if not np.isfinite(low[ids]).all() or not (low[ids]<=high[ids]).all():
        raise ValueError("Empty incident star")
    worst,best = angular_bins(low[ids]),angular_bins(high[ids])
    first = angular_bins(np.einsum("ij,ij->i",normal[hit[seen]],v.normal[seen]))
    if (best>first).any() or (first>worst).any():
        raise ValueError("First hit outside the incident angles")
    return worst,best,first


def pack(v,domain,worst,best):
    """Code 4+ worst bin + four times best bin. Background conventions are shared."""
    if (domain.shape!=v.valid.shape or worst.shape!=best.shape or
            worst.shape!=(int((v.valid&domain).sum()),) or (best>worst).any() or
            (worst>3).any() or best.dtype!=np.uint8 or worst.dtype!=np.uint8):
        raise ValueError("Inconsistent incident angles")
    code = np.zeros(domain.shape,np.uint8)
    code[domain&~v.foreground] = 1
    code[~domain&v.foreground] = 2
    code[domain&v.foreground&~v.valid] = 3
    code[domain&v.valid] = 4+worst+4*best
    return code


def comparisons(study,pin):
    original = basis(study)
    v,domain = original.view,original.mask
    selected = original.active[:int(domain.sum())][v.valid[domain]]
    seen = domain&v.valid

    def inspect(cache,key,item,row,mesh,marks,hit,height):
        if key in LABELS or key=="lines":
            protected = ~original.active
            if (not np.array_equal(mesh.faces,original.mesh.faces) or
                    not np.array_equal(marks,original.support) or
                    not np.array_equal(mesh.xyz[protected],original.mesh.xyz[protected])):
                raise ValueError("An edit moved a protected sample")
            if key!="lines":
                baseline = study.pin["methods"]["lines"]
                for k in ("eyes","spots","regions"):
                    # Regions are stored in the measurements, not the viewer item.
                    if pin["methods"][key][k]!=baseline[k]:
                        raise ValueError("Different local detail checks")
        worst,best,first = envelope(v,mesh,hit,domain)
        code = pack(v,domain,worst,best)
        ok,png = cv2.imencode(".png",code,[cv2.IMWRITE_PNG_COMPRESSION,6])
        if not ok or not np.array_equal(cv2.imdecode(png,cv2.IMREAD_UNCHANGED),code):
            raise ValueError("Lossy incident-angle map")
        qa = read_build(HOME,item["quality"])
        field = qa["steps"][item["build"]]["Front"]
        if bands(first)!=field["normal"]:
            raise ValueError("First hit changed")
        image = cache.blob(png.tobytes(),"png")
        field["fanImage"] = image
        field["fan"] = item["fan"] = bands(worst)
        field["anyCorner"] = bands(best)
        grid = np.full(v.valid.shape,3,dtype=np.uint8)
        grid[seen] = worst
        for crop in qa["windows"][item["build"]]["Front"].values():
            x,y,a,b = crop["box"]
            crop["fan"] = bands(grid[y:b,x:a])
        item["quality"] = sealed(cache,qa)
        depth = front.quality.bins(height[seen]-v.z[seen],front.quality.DEPTH)[0]
        other = front.quality.bins(height[seen]-original.mean[seen],front.quality.DEPTH)[0]
        detail = row["diagnostic"]["detail"] if key in LABELS else {}
        return dict(build=item["build"],mesh=row["glb"],image=image,all=bands(worst),any=bands(best),
                    joint=bands(np.maximum(worst,depth)),repeat=bands(np.maximum(first,other)),
                    three=bands(np.maximum.reduce([worst,depth,other])),
                    active=int(selected.sum()),every=bands(worst[selected]),some=bands(best[selected]),
                    protected=int((~original.active).sum()) if key in LABELS or key=="lines" else None,
                    edited=detail.get("changed"),moveMm=detail.get("moveMm"))
    return inspect


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    study_record = HERE if args.check else front.DEST
    study = experiment()
    pin = read(study_record/PIN)
    measurements,paper = compare(pin,study=study,refined=("lines",*LABELS),
                                 adjacent=comparisons(study,pin))
    if args.check:
        if measurements!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Registered comparison changed")
    else:
        atomic(front.DEST/FILE,encode(measurements))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
