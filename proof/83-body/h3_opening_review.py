"""Fit and reload the two open arm contours on the saved covered front."""
import argparse
from functools import partial
from pathlib import Path

from h3_chin_review import diagonal,control,read,HERE,front,atomic,encode,digest
import h3_opening_fit as fit

PIN = "opening-fit.json"
LABELS = {
    "rimfree": ("No outline limit", "Use the normal field and the turns of adjacent planes. Keep depths matching either estimate fixed."),
    "rimtight": ("Strong outline", "Strongly limit the change of 3D direction at each consecutive boundary point."),
    "rimdepth": ("All steep points", "Allow every steep sample to move, including points already near a measured height."),
    "rimforce": ("Strong depth", "Keep each vertex within 1 mm of either reading fixed. Give the two depths more influence on the remaining disagreements."),
    "opening": ("Protect slopes", "Limit turning on the open contour and on neighbouring triangles. Keep each vertex within 1 mm of either reading fixed."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"patch","headrange")
    regions = fit.region(study,mesh,marks)
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {key:control(study,doc,key)[0] for doc,key in
             (("diagonal","corner"),("tangent","linear"),("tangent","tangent"))}
    extra["headrange"] = anchor
    modules = (fit,fit.projective,fit.contour,fit.dihedral,fit.bank,fit.pinned,fit.sampled)
    code = [Path(__file__),*[Path(t.__file__) for t in modules],
            HERE/"h3_edge_detail.py",HERE/"h3_grazing_fit.py",HERE/"h3_perimeter_fit.py",
            HERE/"h3_chin_fit.py",HERE/"h3_range_balance.py"]
    sig = dict(control=anchor["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,regions,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"opening")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different opening comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=opening&region=torso&x=.13379765&y=-.228006&z=22")
