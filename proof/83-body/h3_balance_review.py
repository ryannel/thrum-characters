"""Rebuild one front comparison from the saved exposures and measure exported files."""
import argparse
import numpy as np

import h3_balance_checks as checks
import h3_balance_fit as fit
import h3_edge_checks as edges
import h3_relief_check as probe
import h3_sample_audit as audit
from h3_range_balance import repeated_depth
from h3_sample_review import (start, front, read_build, read_front, read, HERE, HOME, BANK,
                              Cache, HEIGHT, frames_for, atomic, encode)

FILE = "balance-fit.json"


def replay():
    previous = read(HERE/"feather-samples.json")
    book = read_build(BANK,previous["report"])
    base = book["front"]
    solver,pins,evidence,token,plan = start("feather")
    if (previous["archive"] != evidence["view"] or previous["samples"] != token or
            previous["input"] != plan["image"] or base["samples"] != token or
            base["job"] != solver.spec["job"]):
        raise ValueError("Check saved measurements and camera")
    photo = read_front(solver.spec)
    cache = Cache(HOME,False)
    frame = dict(frames_for(cache,[photo],HEIGHT)[0],used=True)
    methods = {k:base["methods"][k] for k in ("previous","joint","locally","confirm")}
    wider = {k:base["wider"][k] for k in methods}
    relief = read(HERE/"feather-relief.json")
    if relief["report"] != previous["report"] or relief["image"] != pins["image.png"]:
        raise ValueError("Mismatched surface controls")
    relief.pop("review")
    relief["methods"] = {k:relief["methods"][k] for k in methods}
    for key in fit.METHODS:
        methods[key] = fit.build(cache,photo,solver,frame,pins,evidence,token,key)

    # Admit wider checks only after all of the new files have been exported.
    with np.load(solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        tests = {k:audit.controls.prepare(solver.folder,data,plan,k) for k in audit.detail.REGIONS}
    test = tests["head"]
    selected = probe.spots(solver.folder/"image.png",test.box) & probe.core_pixels(test.mask,16)
    if np.argwhere(selected)[:,::-1].tolist() != relief["selectedXY"]:
        raise ValueError("Keep the original foreground and colour probes")
    other = repeated_depth(solver,photo.view)
    results = {}
    for key,item in methods.items():
        if key in fit.METHODS:
            wider[key] = audit.score(cache,item,tests,photo,True)
            relief["methods"][key] = probe.examine(item,photo,other,test,selected)
        r = results[key] = checks.score(cache,photo.view,item,other)
        height = relief["methods"][key]["height"]
        if (height["original"]["within1"]!=r["depth"][0] or height["offset"]["within1"]!=r["offset"][0]
                or height["missing"] or wider[key]["mesh"]!=r["mesh"]):
            raise ValueError("Different hit or detail check")
        print(key,*(round(100*r[k][0]/r["valid"],3) for k in
                    ("depth","normal","both","offset","allThree")),r["worstMm"],flush=True)

    table = dict(base,methods=methods,order=list(methods),wider=wider,relief=relief,balance=results)
    table["edges"] = edges.measure(photo,table,pins["image.png"])
    report = audit.sealed(Cache(BANK,False),dict(book,front=table))
    for k,r in results.items():
        m = relief["methods"][k]
        r["regions"] = {p:{f:v[f] for f in ("aligned","count","raw","cosine","missing","tilt")}
                        for p,v in wider[k]["regions"].items()}
        r["spots"] = m["spots"]["centre"]
        r["eyes"] = {p:v["degrees"] for p,v in m["eyes"].items()}
        r["edges"] = table["edges"]["models"][k]["readings"]
    return dict(schema=1,source=previous["input"],samples=token,baseline=previous["report"],
                report=report,methods=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    measured = replay()
    if args.check:
        if measured != read(HERE/FILE):
            raise ValueError("Changed fit or controls")
    else:
        atomic(front.DEST/FILE,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=balance&before=1&versus=confirm")
