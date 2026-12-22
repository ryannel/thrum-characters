"""Count how much of each small feature survives on the original sensor.

These scores describe agreement with the first photo and its own predicted
fields. A pass here is not evidence that the depth of a digit is correct.
"""
import argparse
import cv2
import numpy as np
from h3_closure import (HOME, read_mesh, read_build, on_grid, read_photo, read, HERE,
                        Camera, digest, encode, atomic, OUTPUT)
from depth.rays import face_geometry


def samples(array,p):
    x,y = np.rint(p).astype(int).T
    if np.any((x<0)|(x>=array.shape[1])|(y<0)|(y>=len(array))):
        raise ValueError("Check clipped finger")
    return array[y,x]


def gaps(mask,hand):
    """Probe between neighbouring distal finger segments in a spread hand.

    Require visible material at both ends and air connected to the outside.
    A hole in a mitten or two missing tips do not make a positive test.
    """
    if hand.shape!=(21,2):
        raise ValueError("Expected five four-point digits and a wrist")
    n,labels = cv2.connectedComponents((~mask).astype("uint8"),connectivity=4)
    if n<2 or mask[0,0]:
        raise ValueError("Require exterior")
    outside = labels==labels[0,0]
    tips = hand[:20:4]
    distal = hand[1:20:4]
    probes = .64*tips+.36*distal
    endpoints = samples(mask,probes)
    tt = np.linspace(0,1,65)[:,None]
    found = []
    for i,(a,b) in enumerate(zip(probes,probes[1:])):
        air = samples(outside,a+(b-a)*tt)
        found.append(bool(endpoints[i:i+2].all() and np.count_nonzero(air)>=2))
    return dict(tips=endpoints.tolist(),gaps=found)


def score(record,photo,home=HOME):
    row = record["frames"][0]
    if row["name"]!="Front" or row["job"]!=photo.meta["job"]:
        raise ValueError("Check original source")
    v = photo.view
    c = Camera(**row['camera'])
    if row["shape"]!=list(v.z.shape) or row["foreground"]!=v.record()["foreground"]:
        raise ValueError("Changing front grid")
    mesh = read_mesh(home,record)
    hit,z = on_grid(c,mesh,v.z.shape)
    actual = hit>=0
    normals,_ = face_geometry(mesh.xyz,mesh.faces)
    match = np.zeros_like(actual)
    ok = v.valid & actual
    match[ok] = np.einsum("ij,ij->i",normals[hit[ok]]@c.R.T,v.normal[ok])>np.cos(np.radians(25))
    j = photo.joints[:,:2]
    region = {}
    yy,xx = np.ogrid[:len(z),:z.shape[1]]
    for name,p,extra in (("face",j[:5],.056),("handA",j[21:42],.03),("handB",j[42:63],.03),
                         ("footA",j[[14,18,19,20]],.035),("footB",j[[13,15,16,17]],.035)):
        x0,y0 = p.min(axis=0)-extra*c.scale
        x1,y1 = p.max(axis=0)+extra*c.scale
        if name=="face":
            y0 -= .08*c.scale
            y1 += .032*c.scale
        local = (xx>=x0)&(xx<=x1)&(yy>=y0)&(yy<=y1)
        valid = v.valid & local
        if not valid.any():
            raise ValueError("Empty region")
        region[name] = dict(outline=float((actual&v.foreground&local).sum()/((actual|v.foreground)&local).sum()),
                            normal=float((match&local).sum()/valid.sum()),
                            range=float(((np.abs(z-v.z)<=.02)&valid&actual).sum()/valid.sum()))
        if name.startswith('hand'):
            region[name].update(source=gaps(v.foreground,p),mesh=gaps(actual,p))
    return region


def report(builds,home=HOME):
    inputs=read(HERE/'h3-turns.json')['files']
    out={}
    original = None
    for name,build in builds.items():
        record=read_build(home,build)
        frame=record["frames"][0]
        if original is None:
            original=frame
            photo=read_photo(frame["job"],inputs,record["span"],factor=frame["shape"][0]//1023)
        if frame!=original:
            raise ValueError("Compare only matching front cameras")
        out[name]=dict(build=build,scores=score(record,photo,home))
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('builds',nargs='+')
    args=cli.parse_args()
    rows=report({b[:10]:b for b in args.builds})
    path=OUTPUT/("regions-"+next(iter(rows))+".json")
    atomic(path,encode(rows))
    print(path)
    for k,row in rows.items():
        s=row["scores"]
        print(k,[(name,*np.round([r["outline"],r["normal"]],3)) for name,r in s.items()])
        for name in ("handA","handB"):
            print(name,*[(sum(s[name][field]["tips"]),sum(s[name][field]["gaps"])) for field in ("source","mesh")])
