"""Check the arm openings on a reconstruction without offsets 1 and 3."""
import argparse
import tempfile

import numpy as np

import h3_depth_reserve as reserve
from h3_depth_reserve import replay
from h3_broad_reserve import baseline
import h3_opening_fit as fit

PIN = "opening-reserve.json"


def evaluate():
    labels = ("arms","steep","disputed","interior")
    def add(study,folder,check,held):
        mesh,marks,export = baseline(study,folder,check,"headrange")
        region = fit.region(study,mesh,marks)
        for key in fit.METHODS:
            export(key,*fit.solve(study,mesh,marks,region,key))
        # Measure the open banks as well as the old ten-pitch interior.
        # Both tests use the same alternating blocks excluded from registration.
        v = study.trial.view
        eligible = study.contact&v.valid
        y,x = np.ogrid[:eligible.shape[0],:eligible.shape[1]]
        odd = eligible&((x//96+y//96)%2==1)
        def select(w):
            area = np.zeros_like(held)
            u,t = np.rint(region.chart[w&region.observed,:2]).astype(int).T
            area[t,u] = True
            return area&odd
        steep = select(fit.movable(region,True)[0])
        disputed = select(fit.movable(region,False)[0])
        arms = select(region.active)
        return dict(arms=arms,steep=steep,disputed=disputed,interior=arms&held)

    with tempfile.TemporaryDirectory(dir=replay.front.DEST) as work:
        result = reserve.compare(work,also=add)
    original = replay.read(replay.HERE/reserve.PIN)
    old = replay.read(replay.HERE/"patch-reserve.json")
    stages = ("protect","adaptive","inset","shared","web","perimeter","arcs","headrange")
    out = {}
    for category in ("methods","controls"):
        table = result[category]
        out[category] = {k:{name:r.pop(name) for name in labels} for k,r in table.items()}
        for name in (*stages,*fit.METHODS):
            if name in table:
                out[category][name]["surface"] = table.pop(name)
    if (result!=original or
            any(out["methods"][k]["surface"]!=old["methods"][k]["surface"] for k in stages)):
        raise ValueError("A reserved-depth control changed")
    for name in ("headrange",*fit.METHODS):
        print(name,out["methods"][name]["disputed"],flush=True)
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured!=replay.read(replay.HERE/PIN):
            raise ValueError("Different arm opening result on reserved depths")
    else:
        replay.atomic(replay.front.DEST/PIN,replay.encode(measured))
