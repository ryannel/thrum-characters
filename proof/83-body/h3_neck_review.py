"""Test one regularizer on a previously unused part of the same head crop."""
import argparse
from functools import partial
from pathlib import Path

import h3_neck_fit as fit
from h3_grazing_review import diagonal,control,read,HERE,front,atomic,encode,digest

PIN = "neck-fit.json"
LABELS = {
    "loose": ("Crop alone", "Transfer turns below the jaw with only the old heights as anchors. Check for disagreement with full-body directions."),
    "firm": ("Strong limit", "Press every triangle beside a measured ray towards the whole-body normal. Inspect the small neck folds."),
    "neck": ("Measured corners", "Apply a lighter limit at measured corners. Leave the added vertices free to recover the fine folds below the jaw."),
    "adaptive": ("Follow the fold", "Keep a firm normal limit where the crop is quiet. Reduce it along coherent turns and keep the original depths as anchors."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"grazing","protect")
    data = fit.patch(study,mesh)
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {key:control(study,doc,key)[0] for doc,key in
             (("diagonal","corner"),("tangent","linear"),("tangent","tangent"))}
    extra["protect"] = anchor
    modules = (fit,fit.lines,fit.projective,fit.pinned,fit.sampled,fit.sampled.fan,fit.tangents,fit.turns)
    code = [Path(__file__),*[Path(t.__file__) for t in modules],
            HERE/"h3_jaw_fit.py", HERE/"h3_edge_detail.py", HERE/"h3_review_detail.py"]
    sig = dict(control=anchor["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,data,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"adaptive")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different neck comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=adaptive&before=1&versus=protect")
