"""Fit and reload corrections inside the camera-aligned detail windows."""
import argparse
from functools import partial
from pathlib import Path

from h3_chin_review import diagonal,control,read,HERE,front,atomic,encode,digest
import h3_patch_fit as fit

PIN = "patch-fit.json"
LABELS = {
    "heights": ("No tilt limit", "Use both depths with a weak slope prior on the head. Allow the displacement to tilt the existing planes."),
    "frameguard": ("Body normals", "Limit changes to the head using the whole-frame direction at every measured corner."),
    "windows": ("Five regions", "Use the whole-frame and tight directions together on the head, hands and feet. Compare the feet separately."),
    "headrange": ("Head only", "Use both normal fields to limit the tilt on the head. Keep the join under the jaw and all vertices outside the head window fixed."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"arc","arcs")
    regions = fit.region(study,mesh)
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {key:control(study,doc,key)[0] for doc,key in
             (("diagonal","corner"),("tangent","linear"),("tangent","tangent"))}
    extra["arcs"] = anchor
    modules = (fit,fit.patches,fit.patches.broad,fit.patches.ray_height,fit.pinned,fit.turns)
    code = [Path(__file__),*[Path(t.__file__) for t in modules],
            HERE/"h3_edge_detail.py",HERE/"h3_jaw_fit.py",HERE/"h3_range_balance.py"]
    sig = dict(control=anchor["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,regions,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"headrange")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different patch comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=headrange&region=head&x=.001776&y=-.394886&z=6.5")
