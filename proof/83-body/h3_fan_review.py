"""Fit and reload three controlled front variants with identical local detail."""
import argparse
from pathlib import Path

import h3_fan_fit as fit
from h3_contact_review import Study, read, HERE, atomic, encode, digest, front
from h3_line_review import PIN as BASE
from h3_range_balance import repeated_depth


PIN = "fan-fit.json"
LABELS = {
    "corners": ("All corners", "Test the triangle against all three observed directions. Keep the earlier limit on the offset between depth estimates."),
    "average": ("Repeated mean", "Use the four-offset mean as the depth target. Keep the original depth check and its penalty on large errors."),
    "cycle": ("Variable depth", "Where a single depth reading varies strongly with sampling, trust it less. Check every corner. The five local regions stay fixed."),
}


def experiment():
    prev = read(HERE/"coupled-fit.json")
    study = Study(Path(BASE).stem,prev["optics"]["factor"])
    if (study.base["optics"]["camera"]!=prev["optics"]["camera"] or
            study.pin["baseline"]!=read(HERE/"edge-fit.json")["report"] or
            study.pin["choice"]!="lines"):
        raise ValueError("Check prior camera and local detail")
    return study


def basis(study):
    row,mesh,support = front.restore(study.base["methods"]["lines"])
    if row["glb"]!=study.pin["methods"]["lines"]["mesh"]:
        raise ValueError("Changed protected regions")
    v = study.trial.view
    chart,active = fit.select(v,mesh,study.contact,[value[2] for value in study.fields.values()])
    return fit.Fit(mesh,support,study.contact,chart,active,v,repeated_depth(study.solver,v))


def compare():
    study = experiment()
    keep = ("previous","body","narrow","detail","follow","lines")
    job = basis(study)
    files = [Path(__file__),Path(fit.__file__),Path(fit.pinned.__file__),Path(fit.fan.__file__),
             Path(fit.projective.__file__),HERE/"h3_range_balance.py"]
    sig = dict(parent=study.pin["report"],code={p.name:digest(p) for p in files})
    extra = {}
    for key,label in LABELS.items():
        extra[key] = study.build(key,label,study.contact,lambda:job.solve(key),sig)
    return study.compare(keep,extra,dict.fromkeys([*keep,*extra],study.contact),"cycle")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Different reloaded hollow or measurements")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=cycle&before=1&versus=lines")
