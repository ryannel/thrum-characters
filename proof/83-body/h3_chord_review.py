"""On the measured rim compare two very local alternatives to an unsupported turn."""
import argparse
from functools import partial
from pathlib import Path

import h3_chord_fit as edge
from h3_tangent_review import diagonal,control,read,HERE,front,atomic,encode,digest

PIN = "chord-fit.json"
LABELS = {
    "chord": ("Depth chords", "Use the measured depth directions across the flagged colour edge. Keep its original depths and normals visible in the scores."),
    "radial": ("Across the rim", "Use the depth direction across the flagged edge. Retain the component along the edge. The displaced strip is uncertain."),
}


def compare():
    study = diagonal.experiment()
    signal = edge.inspect(study)
    anchor = control(study,"tangent","tangent")
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {key:control(study,doc,key)[0] for doc,key in
             (("diagonal","corner"),("tangent","linear"))}
    extra["tangent"] = anchor[0]
    modules = (edge,edge.chords,edge.chords.ray_height,edge.pinned,edge.projective)
    code = [Path(__file__),*[Path(t.__file__) for t in modules],HERE/"h3_cover_review.py",
            HERE/"h3_colour.py",HERE/"h3_metrics.py",HERE/"h3_range_balance.py",HERE/"h3_fan_fit.py"]
    sig = dict(control=anchor[0]["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(edge.solve,study,*anchor[1:],signal,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"radial")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Changed chord proposal")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=radial&before=1&versus=tangent")
