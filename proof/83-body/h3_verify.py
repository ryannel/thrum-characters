"""Audit first hits using exported GLBs alone, independent of the solver cache."""
import argparse
from pathlib import Path
import numpy as np
from h3_closure import (HOME, Camera, read_build, read_mesh, on_grid, read,
                        atomic, encode, digest, OUTPUT)
from h3_hold import common
from depth.rays import digest as grid_digest
from depth.shell.surface import topology


def rays(surface,frame,scale):
    hit,z = on_grid(Camera(**frame["camera"]),surface,frame["shape"],scale)
    valid = hit>=0
    if not np.isfinite(z[valid]).all():
        raise ValueError("Invalid first-hit range")
    return dict(count=int(valid.sum()),empty=int((~valid).sum()),first=grid_digest(hit),
                depth=grid_digest(z[valid]))


def verify_files(root,frames):
    paths = {v for f in frames for v in f['images'].values()}
    for name in paths:
        path = root/name
        if path.name!=name or len(path.stem)!=64 or digest(path)!=path.stem:
            raise ValueError("Check pinned sensor "+name)
    return len(paths)


def verify_prefix(row,index,count,expected_parent):
    stage = row['sequence']
    frames = row["frames"]
    if (stage['index']!=index or stage['total']!=count or row['parent']!=expected_parent or
            [r["used"] for r in frames]!=[j<index for j in range(len(frames))] or
            row["diagnostic"]["stage"]["view"]!=frames[index-1]["name"]):
        raise ValueError("Incorrect prefix or parent")
    if len(set(row["inputs"].values()))!=len(frames):
        raise ValueError("Repeated input")
    if stage['control'] != [r['name'] for r in frames[count:]]:
        raise ValueError("Incorrect check set")
    if stage['control']:
        common(row)


def preserve(prior,name,observed,row):
    if (row["diagnostic"]["pixels"].get(name)!=observed['first'] or
            row["diagnostic"]["stage"]["verified"].get(name)!={"changed":0,"filled":0}):
        raise ValueError("Inconsistent lock record "+name)
    if name in prior and prior[name]!=observed:
        raise ValueError("Changed first-hit triangle, depth or empty ray in "+name)
    prior[name] = observed


def audit(builds,home=HOME):
    if not builds or len(builds)!=len(set(builds)):
        raise ValueError("Choose distinct ordered stages")
    previous,locks = None,{}
    comparison = None
    reviewed = 0
    total = 0
    for i,ident in enumerate(builds,1):
        row = read_build(home,ident)
        verify_prefix(row,i,len(builds),previous)
        frames = row['frames']
        signature = [row['registration'],row['calibration'],row['inputs'],row['sequence']['family'],
                     [dict(f,used=False) for f in frames]]
        if comparison is None:
            comparison = signature
            reviewed = verify_files(home/'review',frames)
        elif signature!=comparison:
            raise ValueError("A camera or reference changed during accumulation")
        surface = read_mesh(home,row)
        for frame in frames[:i]:
            for scale in (1,2):
                k = frame['name']+'@'+str(scale)
                result = rays(surface,frame,scale)
                preserve(locks,k,result,row)
                total += result['count']+result['empty']
        if len(locks)!=2*i:
            raise ValueError("Repeated camera")
        previous=ident
    return dict(stages=len(builds),cameras=len(locks)//2,files=reviewed,rays=total,retained=locks)


def closure(build,parents,proof,home=HOME):
    row = read_build(home,build)
    n = row["closure"]["index"]
    if n<1 or n>len(parents) or row["parent"]!=parents[n-1]:
        raise ValueError("Unrecognised closure parent")
    parent = read_build(home,row['parent'])
    if row["frames"]!=parent["frames"] or row["inputs"]!=parent["inputs"]:
        raise ValueError("Changed cameras in closure")
    mesh = read_mesh(home,row)
    audit = topology(mesh.xyz,mesh.faces)
    if not audit['closed'] or audit!=row["diagnostic"]["audit"]:
        raise ValueError("Closure topology changed")
    if row["settings"].get("paired"):
        f = row["frames"][0]
        for scale in (1,2):
            if rays(mesh,f,scale)!=proof["retained"][f["name"]+'@'+str(scale)]:
                raise ValueError("First view lock lost")
    return dict(components=audit["components"],euler=audit["euler"],faces=audit["faces"],
                frontLock=bool(row["settings"].get("paired")))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("series",type=Path)
    cli.add_argument("closures",nargs="*",type=Path)
    args = cli.parse_args()
    series = read(args.series)
    names = [s["log"]["view"] for s in series["stages"]]
    builds = [series["builds"][k] for k in names]
    proof = audit(builds)
    print("Verified",proof["rays"],"rays in",len(builds),"stages",flush=True)
    for path in args.closures:
        for record in read(path)["stages"].values():
            print(path.name,closure(record["build"],builds,proof))
    atomic(OUTPUT/(args.series.stem+'-verify.json'),encode(proof))
