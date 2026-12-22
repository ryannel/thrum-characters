"""One-camera outline alternatives on the Revised hollow, measured after export."""
import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from h3_sample_review import (start, read_front, read, HERE, HOME, BANK, read_build, front,
                              Cache, atomic, encode, digest, frames_for, HEIGHT)
from h3_sensor_fit import support, sensor, files, tracks, contacts, fit, lift
import h3_sensor_margin as margin
import h3_balance_review as review
from h3_sensor_fit import reject_floor
from depth.integration import ray_height, fringe

PIN = "contact-fit.json"
LABELS = {
    "trace": ("Edge only", "Keep the exact Floor normals mask. Locate the outline between points using colour and the floor direction."),
    "contact": ("Contact", "Use the same edge test in the one-cell strip around that boundary. Excluded measurements still count as misses."),
}


class Study:
    """The five observations of one photograph in a common height chart."""

    def __init__(self, base="lens-half", amount=.5):
        self.pin = read(HERE/(base+".json"))
        self.book = read_build(BANK,self.pin["report"])
        self.base = self.book["front"]
        self.cache = Cache(HOME,False)
        solver,pins,evidence,token,plan = start("feather")
        if (self.pin["samples"]!=token or self.base["samples"]!=token or
            self.pin["source"]!=plan["image"] or plan["image"]!=pins["image.png"] or
            self.base["archive"]!=evidence["view"] or self.base["job"]!=solver.spec["job"]):
            raise ValueError("Check saved sensor study and source of measurements")
        self.solver,self.pins,self.plan = solver,pins,plan
        photo = self.photo = read_front(solver.spec)
        self.trial,self.optics = sensor.calibrate(photo,solver,amount)
        camera = self.trial.view.camera
        self.chart,self.initial,self.anchor = sensor.anchor(self.cache,photo,camera,solver,token,pins)
        self.frame = dict(frames_for(self.cache,[self.trial],HEIGHT)[0],used=True)
        self.fields = support.detail.directions(solver,plan)
        shape = self.chart.z.shape
        self.windows = {k:(ray_height.slopes(camera,n,shape,size=fit.SIZE,box=box)[0],turn,box)
                        for k,(n,turn,box) in self.fields.items()}
        dense = ray_height.slopes(camera,solver.data["normal1536"],shape)[0]
        self.detail = SimpleNamespace(folder=solver.folder,data=dict(normal1536=dense))
        hands = list(tracks.windows(solver,photo.view))
        self.paths = tracks.locate(photo.view,hands)
        self.fine = ray_height.slopes(camera,tracks.details(photo.view,hands),shape)[0]
        self.floor = support.contour.outline(photo,test_floor=True)
        self.shadow = reject_floor(self.floor,photo.joints,self.fields)
        self.ankle = int(np.floor(photo.joints[13:15,1].min()))
        with Image.open(solver.folder/"image.png") as original:
            colour = np.asarray(original.convert("RGB"))
        self.contact,self.sensors = margin.classify(self.floor,self.shadow,colour,self.ankle,self.fields)

    def form(self, key, initial, domain, *, length=.003, sensors=(), refine=None, note=None):
        """Apply chosen measurements to the one open sheet, before contact splits."""
        view = self.chart
        fitted = front.geometry(view,domain,int((view.valid&~domain).sum()))
        source = replace(self.photo,view=fitted)
        z = fringe.extend(initial,fitted.normal,domain,fitted.valid,fitted.camera.scale)
        fn = refine or support.detail.refine
        model,marked,_,info = fn(self.detail,source,z,self.windows,length=length)
        if sensors:
            model,info["rim"] = margin.positions(fitted,model,sensors)
        model,marked,h,contact = contacts.apply(fitted,model,marked,initial,self.fine,self.paths,"fingers")
        info.update(contact)
        info.update(method=key,anchor=self.anchor,edit=note)
        cam = self.trial.view.camera
        model = lift(model,view.camera,cam,logarithmic=True)
        return model,marked,ray_height.decode(cam,h.astype(float)).astype("f"),info

    def build(self, key, label, mask, solve, changes):
        code = [Path(__file__),Path(margin.__file__),Path(fringe.__file__),Path(contacts.__file__),
                Path(contacts.contact.__file__),Path(contacts.fold.__file__),Path(contacts.folds.__file__),
                Path(tracks.__file__),Path(support.detail.__file__),Path(support.contour.__file__),
                HERE/"h3_sensor_fit.py", HERE/"h3_photo_rim.py", HERE/"h3_front_margin.py"]
        sig = dict(code={p.name:digest(p) for p in code},anchor=self.anchor["key"],
                   samples=self.pin["samples"],changes=changes)
        return files.build(self.cache,self.trial,self.frame,self.pins,self.base["archive"],key,
                           label,mask,sig,solve)

    def compare(self, keep, extra, masks, choice):
        """Refresh all scores even for the retained controls. Require one camera."""
        if self.base["optics"]["camera"]!=self.optics["camera"]:
            raise ValueError("Use a separate set of controls for a new camera")
        methods = {k:self.base["methods"][k] for k in keep}
        if set(methods)&set(extra):
            raise ValueError("Cannot replace a pinned method")
        methods.update(extra)
        charts = {k:front.read_build(HOME,r["build"])["diagnostic"]["chart"] for k,r in methods.items()}
        base = dict(self.base,optics=dict(self.base["optics"],charts=charts))
        relief = dict(base["relief"],methods={})
        return review.compare(self.cache,self.trial,self.solver,self.plan,self.pins,self.book,base,
                              relief,methods,{},masks,methods,choice,self.pin["report"])


def compare():
    study = Study()
    extra = {}
    keep = ["previous","body","narrow","detail","shadow"]
    masks = dict.fromkeys(keep,study.floor)
    masks.update(shadow=study.shadow,trace=study.shadow,contact=study.contact)
    for k,label in LABELS.items():
        def solve():
            return study.form(k,study.initial,masks[k],sensors=study.sensors)
        extra[k] = study.build(k,label,masks[k],solve,dict(parent=study.pin["report"]))
    return study.compare(keep,extra,masks,"contact")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = compare()
    if args.check:
        if measured!=read(HERE/PIN):
            raise ValueError("Changed contact measurement")
    else:
        atomic(front.DEST/PIN,encode(measured))
    print("http://127.0.0.1:5204/sculpt/?walk="+measured["report"]+"&run=contact&before=1&versus=narrow")
