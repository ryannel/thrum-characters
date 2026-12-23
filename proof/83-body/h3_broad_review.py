"""Compare displacement scales on the front with all five detail windows fixed."""
import argparse
from functools import partial
from pathlib import Path

import h3_broad_fit as fit
from h3_chin_review import diagonal,control,read,HERE,front,atomic,encode,digest

PIN = "broad-fit.json"
LABELS = {
    "shorter": ("4 samples", "Allow short range changes. Check for the return of a repeating depth pattern."),
    "longer": ("16 samples", "Allow only broad changes in depth. Check how many readings agree at this scale."),
    "room": ("8 · 0.7 mm", "Let both estimates vary by 0.7 mm before pulling the surrounding surface."),
    "broad": ("8 · 0.6 mm", "Fit both depths on an eight-sample lattice. Keep the existing planes and check every corner."),
    "shared": ("45% repeated", "Use 16 samples. Give 45% of the depth influence to the repeated prediction, up from 35%."),
    "guarded": ("Tighter angle", "Keep 16 samples and 45% on repeated depth. Apply the angular constraint from 4.5° instead of 4.7°."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"chin","inset")
    patch = fit.region(study,mesh)
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {key:control(study,doc,key)[0] for doc,key in
             (("diagonal","corner"),("tangent","linear"),("tangent","tangent"))}
    extra["inset"] = anchor
    modules = (fit,fit.broad,fit.fan,fit.projective,fit.body)
    code = [Path(__file__),*[Path(t.__file__) for t in modules],
            HERE/"h3_grazing_fit.py", HERE/"h3_range_balance.py"]
    sig = dict(control=anchor["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,patch,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"shared")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different broad comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=shared&before=1&versus=inset")
