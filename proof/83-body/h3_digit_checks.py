"""Audit exported finger contacts independently of the direction fit."""
import argparse
from dataclasses import replace

import numpy as np
from PIL import Image

from h3_sample_review import (start, read_front, read, HERE, BANK, read_build, front,
                              atomic, encode)
import h3_digit_fit as fit
from h3 import SIZE
from h3_digit_tracks import windows, locate
from h3_front_observe import angle
from h3_front_transfer import sample
from h3_range_balance import repeated_depth
from h3_sample_audit import controls, detail, face_geometry
from h3_transfer_audit import direction_score


def offsets(line, v, repeated, rgb):
    """Where are shadow, depth and opposing slopes along the fitted trace?

    Each measurement uses the same fixed horizontal search band. A shadow
    need not coincide with a change of surface ownership.
    """
    x,y = line.curve[:-1],np.arange(line.start,line.end)
    dx = np.arange(-12,13)*.25
    u,w = (x[:,None]+dx).astype("f"),np.tile(y[:,None],len(dx)).astype("f")
    h,b = v.z.shape
    colour = sample(rgb,(u+.5)*(SIZE[0]/b)-.5,(w+.5)*(SIZE[1]/h)-.5)
    shadow = dx[colour.mean(axis=2).argmin(axis=1)]
    contrast = sample(v.normal[:,:,0],u-.85,w)-sample(v.normal[:,:,0],u+.85,w)
    turn = dx[contrast.argmax(axis=1)]
    i,j = np.rint(x[:,None]+[-3,3]).astype(int).T
    ok = v.valid[y,i]&v.valid[y,j]
    if not ok.any():
        raise ValueError("No visible depth chord")
    def chord(z):
        d = (z[y,j]-z[y,i])[ok]*1000.
        return dict(mm=round(float(np.median(d)),4),votes=int(np.sum(line.side*d>0)))
    return dict(colourDx=round(float(np.median(shadow)),3),
                normalDx=round(float(np.median(turn)),3),count=int(ok.sum()),
                original=chord(v.z),repeat=chord(repeated))


def bands(t, paths, shape):
    """The same parcel of the wider crop for all trials, including misses."""
    y,x = np.indices(t.mask.shape)
    a,b,c,d = t.box
    x = ((x+.5)*(c-a)/t.mask.shape[1]+a)*shape[1]/SIZE[0]-.5
    y = ((y+.5)*(d-b)/t.mask.shape[0]+b)*shape[0]/SIZE[1]-.5
    for line,info in paths:
        region = t.core & (line.distance(x,y)<fit.RADIUS)
        if not region.any():
            raise ValueError("No unseen control pixels")
        yield info["xy"],region


def paired_edges(view, original, found):
    """Construct only indices and projected positions. Do not solve heights."""
    pairs = []
    mesh = original
    for line,_ in found:
        state = fit.split(view,mesh,line,cut=True)
        pairs.append((state["pairs"],line.side))
        mesh = replace(mesh,xyz=state["points"],faces=state["t"],prior=np.zeros(len(state["points"]),"f"))
    return mesh,pairs


def verify(report):
    solver,pins,_,token,plan = start("feather")
    if report["samples"]!=token or report["source"]!=pins["image.png"]:
        raise ValueError("Changed source or sample archive")
    methods = read_build(BANK,report["report"])["front"]["methods"]
    photo = read_front(solver.spec)
    v = photo.view
    domain = fit.support.contour.outline(photo,test_floor=True)
    view = front.geometry(v,domain,int((v.valid&~domain).sum()))
    found = locate(view,list(windows(solver,view)))
    _,original,support = front.restore(methods["floor"])
    clipped,pairs = paired_edges(view,original,found)
    xy = v.camera.project(original.xyz)[:,:2]
    near = np.minimum.reduce([t.distance(*xy.T) for t,_ in found])<fit.RADIUS+.001
    y,x = np.nonzero(view.valid)
    local = np.minimum.reduce([t.distance(x,y) for t,_ in found])<fit.RADIUS
    y,x = y[local],x[local]
    with np.load(solver.folder/"samples/samples.npz",allow_pickle=False) as arrays:
        tests = {k:controls.prepare(solver.folder,arrays,plan,k) for k in ("hand0","hand1")}
    with Image.open(solver.folder/"image.png") as img:
        colour = np.asarray(img.convert("RGB"))
    repeated = repeated_depth(solver,v)
    lines = [dict(info,start=int(t.start),offsets=offsets(t,v,repeated,colour)) for t,info in found]
    results = {}
    camera = v.camera.resample(SIZE[1]/len(v.z))
    for key in ("floor",*fit.METHODS):
        row,mesh,marked = front.restore(methods[key])
        cut = key in ("separate","fingers")
        ref = clipped if cut else original
        if (row["glb"]!=report["methods"][key]["mesh"] or
                not np.array_equal(ref.xyz[:,:2].astype("f"),mesh.xyz[:,:2]) or
                not np.array_equal(ref.faces,mesh.faces) or
                not np.array_equal(support,marked[:len(support)]) or marked[len(support):].any() or
                not np.array_equal(mesh.xyz[:len(near)][~near],original.xyz[~near])):
            raise ValueError("Unexpected change outside the contact test")
        mask = detail.raster(camera.project(mesh.xyz),mesh.faces,*SIZE)[0]>=0
        if key=="floor":
            baseline = mask
        if not np.array_equal(mask,baseline):
            raise ValueError("The native front silhouette changed")
        gaps = [fit.folds.separation(mesh,ids,side) for ids,side in pairs] if cut else []
        hit,_,depth = v.render(mesh.xyz,mesh.faces)
        if not np.array_equal(hit>=0,domain):
            raise ValueError("Different registered foreground")
        normals = face_geometry(mesh.xyz,mesh.faces)[0] @ v.camera.R.T
        errors = angle(normals[hit[y,x]],v.normal[y,x])
        residual = np.abs(depth[y,x]-v.z[y,x])*1000
        windows_checked = []
        for hand,t in tests.items():
            cam = detail.crop_camera(row["frames"][0],SIZE,t.box,t.mask.shape)
            ix = detail.raster(cam.project(mesh.xyz),mesh.faces,*t.mask.shape[::-1])[0]
            seen = ix>=0
            pred = np.zeros((*ix.shape,3))
            pred[seen] = normals[ix[seen]]
            for center,region in bands(t,[(tr,r) for tr,r in found if r["part"]==hand],v.z.shape):
                windows_checked.append(dict(xy=center,raw=direction_score(pred,t.wide,region,seen),
                                      aligned=direction_score(pred,t.adjusted,region,seen)))
        results[key] = dict(mesh=row["glb"],nativeChanges=0,outsideChanges=0,
                            count=len(x),within1=int((residual<=1).sum()),within5=int((errors<=5).sum()),
                            over25=int((errors>25).sum()),worstMm=round(float(residual.max()),4),
                            gaps=gaps,wider=windows_checked)
    return dict(report=report["report"],radius=fit.RADIUS,lines=lines,results=results)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    result = verify(read(base/"digits-fit.json"))
    path = base/"digit-checks.json"
    if args.check:
        if result!=read(path):
            raise ValueError("Different contact audit")
    else:
        atomic(path,encode(result))
    for k,r in result["results"].items():
        print(k,r["count"],r["within1"],r["within5"],r["over25"],r["worstMm"])
