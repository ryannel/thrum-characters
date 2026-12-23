"""Fit and reload the open scalp on the saved covered front."""
import argparse
from functools import partial
from pathlib import Path

from h3_chin_review import diagonal,control,read,HERE,front,atomic,encode,digest
import h3_scalp_fit as fit

PIN = "scalp-fit.json"
LABELS = {
    "capplanes": ("Planes only", "Use the photo and head crop directions plus the change across shared edges. Keep good and disputed heights fixed."),
    "captaut": ("Tight outline", "Strongly limit the change of 3D direction and the departure from a local chord."),
    "capturn": ("Local turns", "Limit turning at each consecutive boundary point. Ease off at corners visible in the photo."),
    "scalp": ("Two spans", "Also limit large excursions in depth over one and three edges. Protect every measured height already close to either prediction."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"opening","opening")
    regions = fit.region(study,mesh,marks)
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {key:control(study,doc,key)[0] for doc,key in
             (("diagonal","corner"),("tangent","linear"),("tangent","tangent"))}
    extra["opening"] = anchor
    modules = (fit,fit.projective,fit.contour,fit.rim,fit.dihedral,fit.bank,fit.pinned,fit.sampled)
    code = [Path(__file__),*[Path(t.__file__) for t in modules],
            HERE/"h3_edge_detail.py",HERE/"h3_grazing_fit.py",HERE/"h3_perimeter_fit.py",
            HERE/"h3_chin_fit.py",HERE/"h3_range_balance.py"]
    sig = dict(control=anchor["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,regions,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"scalp")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different scalp comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=scalp&region=head&x=.0423&y=-.448&z=22")
