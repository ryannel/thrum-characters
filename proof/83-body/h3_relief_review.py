"""Build the hand and foot controls on the original camera and unchanged topology."""
import argparse
from functools import partial
from pathlib import Path

import h3_relief_fit as fit
from depth.integration import hinges
from h3_shift_review import diagonal,control,read,HERE,front,atomic,encode,digest,LABELS as PREVIOUS

PIN = "profile-fit.json"
LABELS = {
    "shortspan": ("Short span", "Fit the shortest bends on the hands and feet. Keep the face and the open edges fixed."),
    "allspan": ("Include face", "Fit three spans on hands, feet and face. Compare forehead dents and the wider head prediction."),
    "multispan": ("Three spans", "Fit three spans on hands and feet. Keep the entire face fixed and keep the open edges intact."),
    "headguard": ("Guarded face", "Include the face. Keep all incident planes fixed at a disputed original normal."),
    "safespan": ("Guarded folds", "Fit three spans on hands and feet. Freeze the face, all cuts and every triangle at a disputed original normal."),
    "firmspan": ("Firmer normals", "Put more weight on the shortest bends and on reliable body normals. Compare the secondary turns."),
    "hinges": ("Shared edges", "Keep the firmer constraints. Compare the change of slope across each interior edge to the close prediction."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"shift","guardedshift")
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {key:control(study,doc,key)[0] for doc,key in
             (("diagonal","corner"),("tangent","linear"),("tangent","tangent"),("scalp","scalp"))}
    for key in PREVIOUS:
        extra[key] = anchor if key=="guardedshift" else control(study,"shift",key)[0]
    model = fit.relief
    modules = (fit,model,hinges,model.pinned,model.projective,model.sampled,model.sampled.fan,
               model.range_shift,model.range_shift.patches)
    code = [Path(__file__),*[Path(t.__file__) for t in modules],
            HERE/"h3_review_detail.py",HERE/"h3_range_balance.py",HERE/"h3_fan_fit.py"]
    sig = dict(control=anchor["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"hinges")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different signed relief comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("Baked measurements",measured["report"])
