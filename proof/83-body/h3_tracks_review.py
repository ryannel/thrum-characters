"""Compare single-cue hollow fronts under the original registered camera."""
import argparse
from functools import partial
from pathlib import Path

from h3_tangent_review import control, diagonal, read, HERE, front, atomic, encode, digest
import h3_tracks_fit as fit

PIN = "tracks-fit.json"
BASE = "sides"
LABELS = {
    "onereading": ("Single depth", "Follow the original body depth alone. Check the fine diagonal bands."),
    "rangeonly": ("Repeated depth", "Average four shifted predictions of the same photograph. Use no normal targets."),
    "directiononly": ("Body normals", "Integrate body normals alone. The origin is free. Check drift in the arms and legs."),
    "tightonly": ("Close-up normals", "Use the same normal integration with five closer predictions from this photograph."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"seams",BASE)
    methods = {BASE:anchor}
    modules = (fit,fit.bends,fit.bends.relief,fit.independent,fit.ray_height,fit.independent.projective)
    code = [Path(m.__file__) for m in modules]+[HERE/"h3_fan_fit.py",HERE/"h3_balance_review.py"]
    sig = dict(control=anchor["build"],code={p.name:digest(p) for p in code})
    plan = fit.layout(study.trial.view.camera,mesh,study.contact)
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,key,plan)
        methods[key] = study.build(key,label,study.contact,generate,sig)
    result = study.compare((),methods,dict.fromkeys(methods,study.contact),BASE)
    if result["methods"][BASE]!=read(HERE/"seams-fit.json")["methods"][BASE]:
        raise ValueError("Changed joint control")
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different separate fits")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("Baked measurements",measured["report"])
