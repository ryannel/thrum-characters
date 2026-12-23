"""Compare local refinement alone with fitting the visible sides of the jaw."""
import argparse
from functools import partial
from pathlib import Path

import h3_chin_fit as fit
from h3_neck_review import diagonal,control,read,HERE,front,atomic,encode,digest

PIN = "chin-fit.json"
LABELS = {
    "divided": ("More triangles", "Divide visible triangles beside the jaw. Keep every position on the same surface."),
    "unsplit": ("Fit only", "Solve the visible planes on the original triangles. Ignore the inferred strip."),
    "chin": ("Refine and fit", "Refine the visible planes, then solve both sides against the registered head and full-frame measurements."),
    "inset": ("Fine edge", "Follow the jaw with a narrower row of visible triangles. The connector stays inferred and receives no observations."),
}


def span(study):
    row,mesh,_ = front.restore(study.base["methods"]["follow"])
    return len(mesh.xyz)-row["diagnostic"]["detail"]["new"],len(mesh.xyz)


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"neck","adaptive")
    region = span(study)
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {key:control(study,doc,key)[0] for doc,key in
             (("diagonal","corner"),("tangent","linear"),("tangent","tangent"))}
    extra["adaptive"] = anchor
    modules = (fit,fit.bank,fit.dihedral,fit.projective,fit.pinned,fit.sampled,fit.sampled.fan,
               fit.tangents,fit.turns)
    code = [Path(__file__),*[Path(t.__file__) for t in modules],
            HERE/"h3_jaw_fit.py", HERE/"h3_edge_detail.py", HERE/"h3_refine.py",HERE/"h3_front_folds.py"]
    sig = dict(control=anchor["build"],span=list(region),code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,region,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"inset")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different chin comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=inset&before=1&versus=adaptive")
