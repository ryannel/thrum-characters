"""Separate experimental correction for the normal response at colour marks."""
import argparse
import cv2
import numpy as np
from scipy import ndimage

import h3_photo_maps as photo
from h3_photo_maps import OUT, mosaic, quantiles
from h3_photo_normals import blank, export
from h3_photo_checks import conditions
from depth.photo_fields import rims


def compose(prior,key,*,broad=False):
    mask = photo.traced()
    parent = OUT/prior
    info = photo.read(parent/"normal.json")
    if info["field"]!=photo.sha(parent/"normal.npy") or info["extended"] or info["outline"]!=photo.TRACED:
        raise ValueError("Check input observations")
    home = OUT/key
    home.mkdir(exist_ok=True,parents=True)
    source = np.load(parent/"normal.npy",mmap_mode="r")
    result = blank(home,"normal",mask)
    result[:] = source
    changed = np.zeros(mask.shape,"uint16")
    params = {}
    for name,(a,b),mark in conditions():
        y,x = ndimage.center_of_mass(mark)
        axis = (x,y)
        # A re-entrant lower boundary supplies a negative check only.
        radius = rims.rays(mark,axis,diagnostic=name=="lower")
        pad = 100 if broad else 0
        axis = x+pad,y+pad
        box = np.s_[b-pad:b+len(mark)+pad,a-pad:a+mark.shape[1]+pad]
        field = source[box]
        infer = rims.broad if broad else rims.estimate
        delta,report = infer(field,axis,radius,guard=1.)
        sel = np.linalg.norm(delta,axis=2)>0
        if name=="lower" and sel.any():
            raise ValueError("Only isolated upper marks were tested for this inference")
        if sel.any():
            if not mask[box][sel].all() or changed[box][sel].any():
                raise ValueError("Overlapping or unsupported correction")
            result[box][sel] = mosaic.unit(field[sel]+delta[sel])
            angles = mosaic.angles(field[sel],result[box][sel])
            changed[box][sel] = np.maximum(1,np.rint(angles*1000)).astype("uint16")
            report["changeDeg"] = quantiles(angles)
        params[name] = report
        print(name,report,flush=True)
    stats = dict(prior=prior,parent=info["field"],profiles=params,changed=int((changed>0).sum()),
                 changeMask=photo.save(home/"normal-changes.png",changed))
    export(home,mask,result,np.zeros_like(mask),stats)
    print(key,stats["field"])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prior",choices=("balanced","context","torso","drift"))
    cli.add_argument("--broad",action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    compose(args.prior,args.prior+("-broad" if args.broad else "-rim"),broad=args.broad)
