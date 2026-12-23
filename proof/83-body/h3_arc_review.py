"""Compare localized disagreements at the two upper covers on a fixed front."""
import argparse
from functools import partial
from pathlib import Path

from h3_chin_review import diagonal,control,read,HERE,front,atomic,encode,digest
import h3_arc_fit as fit

PIN = "arc-fit.json"
LABELS = {
    "capped": ("Keep normals", "Penalise disagreements over 4.5° with the original directions, including at the colour edge."),
    "shortarc": ("Short reach", "Use the depth slope across each selected arc. Resist movement at a short screen length."),
    "twoway": ("Both slopes", "Use the measured depth directions both across and along the selected arcs."),
    "arcs": ("Across arcs", "Use depth across the selected arcs. Keep the existing slope along each edge. Check the original normals separately."),
}


def compare():
    study = diagonal.experiment()
    anchor,mesh,marks = control(study,"perimeter","perimeter")
    signal = fit.inspect(study)
    keep = ("previous","body","narrow","detail","follow","cycle")
    extra = {key:control(study,doc,key)[0] for doc,key in
             (("diagonal","corner"),("tangent","linear"),("tangent","tangent"))}
    extra["perimeter"] = anchor
    modules = (fit,fit.arcs,fit.chords,fit.chords.ray_height,fit.projective,fit.pinned,fit.sampled,fit.sampled.fan)
    code = [Path(__file__),*[Path(t.__file__) for t in modules],
            HERE/"h3_chord_fit.py",HERE/"h3_range_balance.py",HERE/"h3_colour.py",
            HERE/"h3_cover_review.py",HERE/"h3_fan_fit.py"]
    sig = dict(control=anchor["build"],code={p.name:digest(p) for p in code})
    for key,label in LABELS.items():
        generate = partial(fit.solve,study,mesh,marks,signal,key)
        extra[key] = study.build(key,label,study.contact,generate,sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"arcs")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different colour arc comparison")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=arcs&before=1&versus=perimeter&region=torso&x=0&y=-.2021&z=4.5")
