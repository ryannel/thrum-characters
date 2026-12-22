"""Reproduce the head solver comparison for one front photo, entirely offline."""
import argparse
from pathlib import Path
import numpy as np

import h3_capture_review as front
import h3_capture_samples as samples
import h3_capture_fit as fit
from h3_capture_front import bundle, read_front, RAW, HEIGHT, HERE, read, digest
from h3_transfer_review import BANK, HOME, Cache, encode, read_build
from h3_ordered import atomic
from h3_sequence import frames_for


def start(name):
    front.require_front(name)
    spec,pins,evidence = bundle(name)
    base = RAW/spec["job"]
    plan = samples.plan(base,pins["image.png"],pins["fields.npz"])
    token = samples.verify(base/"samples",plan)
    with np.load(base/"samples/samples.npz",allow_pickle=False) as data:
        solver = fit.OneFrame(spec,plan,fit.training_arrays(data,plan))
    return solver,pins,evidence,token,plan


def build(name):
    solver,pins,evidence,token,plan = start(name)
    photo = read_front(solver.spec)
    cache = Cache(HOME,False)
    frame = dict(frames_for(cache,[photo],HEIGHT)[0],used=True)
    archive = evidence["view"]
    old = read(HERE/(name+"-shell.json"))
    previous = read_build(BANK,old["report"])
    if (previous["front"]["job"]!=solver.spec["job"] or old["archive"]!=archive or
            previous["studies"]["orbitSelected"]!=archive):
        raise ValueError("Check original two methods and photo")
    methods = {k:previous["front"]["methods"][k] for k in previous["front"]["order"]}
    add_measurements(cache,photo,frame,pins,evidence,archive,token,solver,methods)
    return solver,photo,methods,archive,token,plan


def add_measurements(cache,photo,frame,pins,evidence,archive,token,solver,methods,selected=None):
    inputs = {k:digest(HERE/k) for k in ("h3_capture_fit.py","h3_front_observe.py","h3_local.py")}
    deps = dict(samples=token,code=inputs)
    for method,description in fit.METHODS.items():
        if selected is not None and method not in selected:
            continue
        trial = dict(dependencies=deps,description=description)
        methods[method] = front.build(cache,photo,frame,pins,evidence,method,archive,
                                      trial=trial,solver=solver.solve)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--take",choices=["feather"],required=True)
    args=cli.parse_args()
    build(args.take)
