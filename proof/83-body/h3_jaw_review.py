"""Recheck the lower jaw on the same saved front with a continuous exterior."""
import argparse
from pathlib import Path

from h3_sample_review import read, HERE, front, atomic, encode, digest
from h3_contact_review import Study
import h3_jaw_fit as fold

PIN = "jaw-fit.json"
LABELS = {
    "continuous": ("Continuous", "Fit both measured scales near the jaw. Keep the existing triangles. Compare with Closer range."),
    "follow": ("Traced fold", "Follow the step in the tight head map. Preserve the earlier fit outside the jaw. The connector is inferred. Inspect it in free orbit."),
    "strip": ("Jaw fold", "Fit the same two scales separately across the step. The thin connecting strip is inferred. Orbit to inspect it."),
}


def experiment(base="coupled-fit"):
    anchor = read(HERE/(base+".json"))
    study = Study(base,anchor["optics"]["factor"])
    if study.base["optics"]!=anchor["optics"]:
        raise ValueError("Check prior camera metadata")
    return study


def compare():
    study = experiment()
    key = "paired"
    source = study.base["methods"][key]
    row,mesh,supported = front.restore(source)
    if row["glb"]!=study.pin["methods"][key]["mesh"]:
        raise ValueError("Different base hollow")
    inputs = fold.inputs(study)
    mask = study.contact
    extra = {}
    keep = ("previous","body","narrow","detail",key)
    for name in ("continuous","strip","follow"):
        label = LABELS[name]
        def solve():
            return fold.fit(study.trial.view,mesh,supported,mask,inputs,separate=name!="continuous",
                            follow=name=="follow",length=.012 if name=="follow" else .008)
        code = {p.name:digest(p) for p in (Path(__file__),Path(fold.__file__),
                Path(fold.crease.__file__),Path(fold.projective.__file__))}
        extra[name] = study.build(name,label,mask,solve,dict(parent=study.pin["report"],
                                   geometry=source["build"],code=code))
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],mask),"follow")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("The reloaded hollow or measurements changed")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=follow&before=1&versus=paired")
