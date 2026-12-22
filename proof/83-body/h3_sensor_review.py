"""Calibrate, fit, export and remeasure one saved front in one candidate camera."""
import argparse
from dataclasses import replace

from h3_sample_review import (start, read_front, read, HERE, HOME, BANK, read_build, front,
                              Cache, atomic, encode)
from h3_range_balance import repeated_depth
import h3_balance_review as review
import h3_sensor_height as sensor
import h3_sensor_fit as model
from h3_sensor_bounds import contradiction

FRACTIONS = {"half":.5,"full":1.}


def compare(name):
    pin = read(HERE/"digits-fit.json")
    book = read_build(BANK,pin["report"])
    base = book["front"]
    solver,pins,evidence,token,plan = start("feather")
    if (pin["samples"]!=token or base["samples"]!=token or pin["source"]!=plan["image"] or
            base["archive"]!=evidence["view"] or base["job"]!=solver.spec["job"]):
        raise ValueError("Check the registered photograph and observation bundle")
    photo = read_front(solver.spec)
    cache = Cache(HOME,False)
    trial,info = sensor.calibrate(photo,solver,FRACTIONS[name])
    keys = list(model.LABELS) if name=="half" else ["previous","body","narrow","detail"]
    methods,masks = model.build(cache,photo,trial,solver,pins,evidence,token,plan,methods=keys)
    # This camera has different ray directions. Recalculate both bounds.
    repeated = replace(trial.view,z=repeated_depth(solver,photo.view))
    def bounds(v):
        return [contradiction(v,margin=eps) for eps in (0.,.001)]
    relief = dict(base["relief"],methods={},offsetChecks=bounds(repeated))
    charts = {k:front.read_build(HOME,r["build"])["diagnostic"]["chart"] for k,r in methods.items()}
    camera = dict(info,parallelReport=pin["report"],parallelMethod="fingers",charts=charts)
    base = dict(base,optics=camera,contradictions=bounds(trial.view))
    result = review.compare(cache,trial,solver,plan,pins,book,base,relief,methods,{},masks,methods,
                            model.CHOICE,pin["report"])
    return dict(result,optics=camera)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lens",choices=list(FRACTIONS),required=True)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare(args.lens)
    path = "lens-"+args.lens+".json"
    if args.check:
        if measured!=read(HERE/path):
            raise ValueError("Changed optical fit or controls")
    else:
        atomic(front.DEST/path,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run="+
          measured["choice"]+"&before=1&versus=previous")
