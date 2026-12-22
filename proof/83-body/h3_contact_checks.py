"""Measure projected boundaries against fixed marks in the native photo."""
import argparse

import numpy as np

from h3_sample_review import read, read_build, front, HERE, BANK, atomic, encode
from depth.section import Portrait

METHODS = ("narrow","shadow","trace","contact")
PIN = "contact-checks.json"


def distance(points, segments):
    """Point to segment distances. Nearest vertices alone penalise long triangles."""
    if (points.ndim!=2 or points.shape[1]!=2 or segments.ndim!=3 or segments.shape[1:]!=(2,2)
            or not len(segments) or not len(points) or not np.isfinite(points).all()
            or not np.isfinite(segments).all()):
        raise ValueError("Check outline marks and edges")
    a,b = segments[:,0],segments[:,1]
    p = b-a
    den = np.einsum("ij,ij->i",p,p)
    if np.any(den<1.e-12):
        raise ValueError("Collapsed outline edge")
    q = points[:,None,:]-a
    t = (np.einsum("ijk,jk->ij",q,p)/den).clip(0,1)
    return np.linalg.norm(q-t[:,:,None]*p,axis=-1).min(axis=1)


def boundary(mesh, camera, scale, top):
    xy = (camera.project(mesh.xyz)[:,:2]+.5)*scale-.5
    tri = mesh.faces[(xy[mesh.faces,1]>top).any(axis=1)]
    pairs = np.concatenate([tri[:,[0,1]],tri[:,[0,2]],tri[:,[1,2]]])
    segments,counts = np.unique(np.sort(pairs,axis=1),axis=0,return_counts=True)
    return xy[segments[(counts==1)&(xy[segments,1]>top).all(axis=1)]]


def summary(d):
    return dict(count=len(d),within2=int((d<=2).sum()),over4=int((d>4).sum()),
                median=round(float(np.median(d)),4),p95=round(float(np.percentile(d,95)),4),
                worst=round(float(d.max()),4))


def verify(pin, names):
    marks = read(HERE/"contact-marks.json")
    book = read_build(BANK,pin["report"])["front"]
    pts = {k:np.asarray(marks[k],float) for k in ("foot0","foot1")}
    size = marks["size"]
    if (pin["source"]!=marks["image"] or book["sensors"]["source"]!=marks["image"]
            or book["sensors"]["size"]!=size or any(np.any((p<0)|(p>=size)) for p in pts.values())):
        raise ValueError("Check the fixed colour reference")
    # Keep the entire exterior in the lower quarter. No region-specific crops
    # or seam labels are supplied by the method under test.
    top = .75*size[1]
    out = {}
    for key in names:
        m = pin["methods"][key]
        item = book["methods"][key]
        row,mesh,_ = front.restore(item)
        frame = row["frames"][0]
        if (row["glb"]!=m["mesh"] or item["build"]!=m["build"] or
                frame["camera"]!=book["optics"]["camera"] or marks["image"]!=row["inputs"][frame["job"]]):
            raise ValueError("Different capture, camera or export")
        cam = Portrait(**frame["camera"])
        edges = boundary(mesh,cam,np.array(size)/frame["shape"][::-1],top)
        ds = {k:distance(x,edges) for k,x in pts.items()}
        out[key] = dict(mesh=row["glb"],excluded=m["measuredMissing"],
                        both=summary(np.concatenate(list(ds.values()))),
                        **{k:summary(d) for k,d in ds.items()})
    return dict(report=pin["report"],marks=marks["image"],methods=out)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = verify(read(HERE/"contact-fit.json"),METHODS)
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Changed outline or marks")
    else:
        atomic(front.DEST/PIN,encode(measured))
    for k,t in measured["methods"].items():
        print(k,t["both"])
