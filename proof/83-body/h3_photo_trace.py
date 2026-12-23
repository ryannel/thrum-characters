"""Audit one or more points of the current pair. A copied URL is parsed locally."""
import argparse
import json
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

import h3_photo_maps as photo
import h3_photo_depth as depth
import h3_photo_composite as direct
from h3_photo_finish import PIN, HERE, check_bundle
from h3_photo_viewer import camera, slopes
from h3_photo_maps import OUT, SIZE, mosaic, read, sha
from h3_photo_refine import weight, contributing


def point(coords):
    x,y = coords
    if not (0<=x<SIZE[0] and 0<=y<SIZE[1]):
        raise ValueError("Choose a pixel on the original photo")
    return x,y


def linked(url,proof):
    """Use only the numerical mark. Ignore free text and never follow a link."""
    info = urlsplit(url)
    q = parse_qs(info.query,keep_blank_values=True,max_num_fields=100)
    def single(k):
        v = q.get(k,[])
        if len(v)!=1:
            raise ValueError("Choose Inspect a pixel on the current map and copy its link")
        return v[0]
    panel = single("on")
    if panel not in ("a","b") or info.path.rstrip("/")!="/references":
        raise ValueError("Expected a front-map inspection link")
    if "fields" in q:
        ok = single("fields")==proof["menu"] and not {"geometry","a","b"}.intersection(q)
    else:
        ok = single("geometry")==proof["menu"] and single(panel)==proof["keys"]["maps"]
    if not ok:
        raise ValueError("The marked panel must show the current composite")
    return point((int(single("mx")),int(single("my"))))


def normal_rows(name,row,x,y,prior,current,base,spec,records):
    """Retain the fitted rotations, but sample the verified photo outline."""
    old = direct.window(prior,name,row,spec,records)
    paired,metadata = direct.register(prior,base,name,old,"balanced")
    now = direct.window(current,name,row,spec,records)
    fields = [(f,r) for f,(_,r) in zip(now,paired,strict=True)]
    vec,mass = direct.observe(x,y,fields)
    coeff = weight(x,y,row,mass)
    sources = [[] for _ in x]
    for i,(f,r) in enumerate(fields):
        direction,support = f.read(x,y)
        aligned = direction@r.T
        u,v = mosaic.corrected_coordinates(x,y,f.box,f.mass.shape)
        name_in = name if i==0 else name+"_flip" if row["level"]=="part" else "original_"+name
        for j in range(len(x)):
            item = dict(input=name_in,cell=[float(u[j]),float(v[j])],mass=float(support[j]))
            if support[j]>0:
                item.update(unregistered=direction[j].tolist(),registered=aligned[j].tolist())
            sources[j].append(item)
    return vec,coeff,sources,metadata


def height_rows(name,row,x,y,prior,current,base,spec,records):
    old = photo.fresh(prior,name,spec,records,"pointmap")
    cal,meta = depth.calibrate(base,old)
    obs = photo.fresh(current,name,spec,records,"pointmap")
    corrected,meta["carrier"] = depth.period.adjust(obs,adaptive=True)
    value,mass = depth.project(corrected,cal,x,y)
    coeff = weight(x,y,row,mass)
    before,_ = depth.project(obs,cal,x,y)
    unregistered,_ = obs.read(x,y)
    u,v = mosaic.corrected_coordinates(x,y,obs.box,obs.mass.shape)
    sources = []
    for j in range(len(x)):
        item = dict(cell=[float(u[j]),float(v[j])],mass=float(mass[j]),reads=len(records[name]["offsets"]))
        if mass[j]>0:
            item.update(rawZ=float(unregistered[j]),beforeMm=1000.*float(before[j]),
                        correctedMm=1000.*float(value[j]))
        sources.append(item)
    return value,coeff,sources,meta


def trace(points):
    proof = read(HERE/PIN)
    home,_ = check_bundle(proof)
    prior,current = photo.traced(),photo.checked_outline()
    x,y = np.asarray([point(p) for p in points],int).T
    use = current[y,x]
    rows = [dict(x=int(a),y=int(b),foreground=bool(keep),contributors={}) for a,b,keep in zip(x,y,use)]
    if not use.any():
        return rows
    wanted = np.flatnonzero(use)
    x,y = x[use],y[use]
    nref = photo.standard(prior,"1024")
    zref = depth.foreground(prior)
    spec,nrecords = photo.measures("normal")
    other,zrecords = photo.measures("pointmap")
    if spec!=other:
        raise ValueError("Incompatible windows")
    if sha(OUT/"balanced/normal.json")!=read(HERE/"photo-composites.json")["normal"]["balanced"]["log"]:
        raise ValueError("Check original normal registrations")
    normals = read(OUT/"balanced/normal.json")["windows"]
    depths = read(home/"depth.json")["windows"]
    weights = np.zeros((2,len(x)),"f")
    total = np.zeros((len(x),3),"f")
    height = np.zeros(len(x),"f")
    for name,row,take in contributing(spec,x,y):
        a,b = x[take],y[take]
        n,w,angles,nmeta = normal_rows(name,row,a,b,prior,current,nref,spec,nrecords)
        z,h,readings,zmeta = height_rows(name,row,a,b,prior,current,zref,spec,zrecords)
        if normals[name]["observations"]!=nmeta or any(depths[name][k]!=v for k,v in zmeta.items()):
            raise ValueError("Different registration for "+name)
        total[take] += n*w[:,None]
        height[take] += z*h
        weights[0,take] += w
        weights[1,take] += h
        for j,p in enumerate(wanted[take]):
            rows[p]["contributors"][name] = dict(normal=angles[j],depth=readings[j],
                direction=n[j].tolist() if w[j] else None,normalWeight=float(w[j]),depthWeight=float(h[j]))
    if np.min(weights)<1.e-6:
        raise ValueError("Unsupported foreground")
    direction = mosaic.unit(total/weights[0,:,None])
    z = height/weights[1]
    direct_n = np.load(home/"normal.npy",mmap_mode="r")[y,x]
    field = np.load(home/"depth.npy",mmap_mode="r")
    direct_z = field[y,x]
    slope,ok = slopes.directions(field,current,x,y,camera())
    disagreement = mosaic.angles(direct_n,slope)
    if (np.max(abs(direction-direct_n))>1.e-6 or np.max(abs(z-direct_z))>1.e-7 or
            not np.isfinite(direction).all() or not np.isfinite(z).all()):
        raise ValueError("Point replay differs from the frozen pair")
    for j,p in enumerate(wanted):
        rows[p].update(direction=direct_n[j].tolist(),heightMm=float(direct_z[j])*1000.,
                       slope=slope[j].tolist() if ok[j] else None,
                       differenceDeg=float(disagreement[j]) if ok[j] else None)
        for record in rows[p]["contributors"].values():
            record["normalWeight"] /= float(weights[0,j])
            record["depthWeight"] /= float(weights[1,j])
    return rows


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--point",action="append",nargs=2,type=int,metavar=("X","Y"))
    cli.add_argument("--link",action="append",help="Copy link after inspecting a composite pixel")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    proof = read(HERE/PIN)
    coords = (args.point or [])+[linked(url,proof) for url in args.link or []]
    if not coords:
        cli.error("Supply --link or --point X Y")
    print(json.dumps(dict(menu=proof["menu"],photo=proof["photo"],points=trace(coords)),
                     indent=2,allow_nan=False))
