"""Known extra colour marks and a controlled false turn. No image generation."""
import argparse

import numpy as np

from h3_arc_review import HERE, read, atomic, encode, front
from h3_edge_response import SOURCES, controls, other, distance, angle, rotate, unit
from depth.integration import arcs, chords
from depth.section import Portrait

PIN = "arc-controls.json"


def planted():
    """Test a false turn added to a field with fine repeated grooves.

    Also test the identical turn supported in depth, and the original
    unmodified shape. These analytic directions have no sampling noise.
    """
    shape = (151,159)
    cx,cy,radius = (78.5,73.75,43.)
    r,axis = distance(shape,(cx,cy,radius))
    y,x = np.indices(shape)-np.array([cy,cx])[:,None,None]
    n = unit(np.dstack((.009*x+.035*np.sin(x*1.6),-.006*y,np.ones_like(x))))
    signed = (r-1)*radius
    delta = np.deg2rad(16.)*arcs.ramp(1.-abs(signed)/5.)
    changed = rotate(n.reshape(-1,3),axis.reshape(-1,3),delta.ravel()).reshape(n.shape)
    valid = np.ones(shape,bool)
    report = {}
    for key,source,target in (("clean",n,n),("confirmed",changed,changed),("added",changed,n)):
        wt,note = arcs.confidence(r<1.,valid,source,[target])
        use = wt>0
        out = source.copy()
        if use.any():
            goal = chords.radial(source[use],target[use],np.column_stack([x[use],y[use]]))
            out[use] = unit(out[use]+wt[use,None]*(goal-out[use]))
        near = delta>np.deg2rad(5.)
        def error(field):
            return np.percentile(angle(field[near],target[near]),[50,95,100]).round(6).tolist()
        report[key] = dict(note,changed=int(use.sum()),test=int(near.sum()),
                           before=error(source),after=error(out))
    return report


def local_fields():
    """The nine earlier test marks at their original sample density."""
    for key,folder,_ in controls():
        if key not in (*SOURCES,"even48"):
            continue
        meta = read(folder/"fields.json")["regions"]["_crop"]
        w,h = meta["size"]
        cy = .53 if key in SOURCES else .48
        pos = (.5*w+.5*w/meta["input"][0]-.5,cy*h+.5*h/meta["input"][1]-.5,.05*w)
        with np.load(folder/"fields.npz",allow_pickle=False) as data:
            base = unit(data["normal_crop"]),data["pointmap_crop"]
            for k in (["control"] if key in SOURCES else ["Hard","Quarter","Half"]):
                yield key if key in SOURCES else "crop"+k,pos,base,(unit(data["normal_"+k]),data["pointmap_"+k])
    other.job.check(other.BANK)
    for k in ("hard","fade"):
        yield ("frame"+k.title(),other.job.DISK,(other.directions(),other.frame("base")),
               (other.directions(k),other.frame(k)))


def test_control(position, clean, marked):
    """Fixed local parallel camera from the unmarked XYZ spacing.

    Three marked crop controls retain Z only. Use the same calibration
    for both versions, estimated at the perimeter of the test patch.
    """
    cx,cy,radius = position
    r,_ = distance(clean[0].shape[:2],position)
    y,x = np.where((r>1.3)&(r<1.6))
    xyz = clean[1].astype(float)
    step = np.median(np.r_[xyz[y,x+4,0]-xyz[y,x-4,0],
                           xyz[y+4,x,1]-xyz[y-4,x,1]])/8.
    if not np.isfinite(step) or step<=0:
        raise ValueError("Check test camera")
    cam = Portrait(np.eye(3),1./step,[0.,0.,0.],[cx,cy],0.)
    def sample(pair):
        n,points = pair
        z = points[...,2] if points.ndim==3 else points
        d,valid = chords.secants(cam,-z,np.ones_like(z,bool),4)
        weight,note = arcs.confidence(r<1.,valid,n,(d,))
        return dict(note,changed=int((weight>0.).sum()))
    band = abs(r-1.)*radius<=6.
    return dict(height=int(r.shape[0]),radius=radius,clean=sample(clean),marked=sample(marked),
                degrees=np.percentile(angle(clean[0][band],marked[0][band]),[50,95]).round(5).tolist())


def evaluate():
    out = dict(analytic=planted(),paired={})
    for key,pos,clean,marked in local_fields():
        out["paired"][key] = test_control(pos,clean,marked)
        print(key,out["paired"][key]["marked"],flush=True)
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different colour arc controls")
    else:
        atomic(front.DEST/PIN,encode(measured))
