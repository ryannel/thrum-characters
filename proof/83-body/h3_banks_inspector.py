"""Show the latest registered mesh with unchanged raw, preview and solver inputs."""
import argparse
import numpy as np

import h3_front_sections as cuts
import h3_offset_agreement as offsets
import h3_map_inspection as inspections
from h3_front_limits import areas, face_geometry, front
from h3_banks_audit import MENU, RESERVED
from h3_joint_inspector import PIN as SOURCE
from h3_banks_local import FILE as PROBE, PIN as FIT
from raster import raster

PIN = "banks-study.json"


def publish(pin,reserve,probe,fit):
    book = cuts.read_build(cuts.BANK,pin["report"])
    study = book["front"]
    previous = cuts.read(cuts.HERE/SOURCE)
    original = cuts.read_build(cuts.BANK,previous["report"])["front"]
    m = original["nativeMaps"]
    section = study["sections"]
    old,row = original["methods"]["joint"],study["methods"]["banks"]
    if (study["choice"]!="banks" or original["choice"]!="joint" or
            m["photo"]!=section["photo"] or m["samples"]!=study["samples"] or
            study["methods"]["joint"]!=old or section["prior"]["choice"]!="joint" or
            m["inspection"]["mesh"]!=section["prior"]["mesh"] or
            original["optics"]["camera"]!=study["optics"]["camera"] or
            m["inputs"]["camera"]!=study["optics"]["camera"]):
        raise ValueError("Different photo, camera, support or parent fit")
    record,model,flags = front.restore(row)
    initial,prior,support = front.restore(old)
    if (record["glb"]!=section["mesh"] or initial["glb"]!=section["prior"]["mesh"] or
            not np.array_equal(flags,support) or not np.array_equal(prior.faces,model.faces) or
            not np.array_equal(model.prior,prior.prior) or record["frames"]!=initial["frames"]):
        raise ValueError("Different observations or topology")
    solver,_,_,token,plan = cuts.start("feather")
    if token!=m["samples"] or plan["image"]!=m["photo"]:
        raise ValueError("Wrong saved measurements")
    cam = cuts.Portrait(**study["optics"]["camera"])
    v = cuts.sensor(cuts.read_front(solver.spec).view,cam)
    shape = v.z.shape
    hit,_,z = v.render(model.xyz,model.faces)
    hit0,_,_ = v.render(prior.xyz,prior.faces)
    native = cam.resample(cuts.SIZE[0]/shape[1])
    screen = raster(native.project(model.xyz),model.faces,*cuts.SIZE)[0]>=0
    paths = cuts.read_build(cuts.HOME,m["inspection"]["paths"])
    if (not np.array_equal(hit>=0,hit0>=0) or inspections.contour(screen)!=paths["sculpt"] or
            record["frames"][0]["images"]["mask"]!=m["inspection"]["previous"]):
        raise ValueError("Different traced outline")
    # Keep every inspection layer for the identical input and silhouette.
    # An outline trial from the previous geometry remains on its original report.
    m["inspection"].pop("trial",None)
    m["inputs"]["mesh"] = m["inspection"]["mesh"] = record["glb"]
    study["nativeMaps"] = m
    if (probe["export"]!=fit["report"] or probe["source"]!=dict(mesh=initial["glb"],
            photo=m["photo"],samples=token,camera=study["optics"]["camera"])):
        raise ValueError("Check jaw analysis and original mesh")
    if reserve["samples"]!=token or reserve["photo"]!=m["photo"]:
        raise ValueError("Wrong reserve")
    regions = {}
    for key in ("joint","boundedbanks","banks"):
        if probe["jaw"]["methods"][key]["mesh"]!=study["balance"][key]["mesh"]:
            raise ValueError("Different inspected surface")
        control = reserve["methods"][key]
        if control["surface"]["blocks"]!=study["pairs"]["fans"][key]["shift"]["held"]:
            raise ValueError("Wrong reserved measurements")
        regions[key] = {area[5:]:dict(both=v["both"],count=v["count"]) for area,v in control.items()
                        if area.startswith("crop_")}
    study["banks"] = dict(jaw=probe["jaw"],reserve=regions,parent=initial["glb"],mesh=record["glb"],
                          earlier=previous["report"],block=cuts.BLOCK)
    seen = (hit>=0)&v.valid
    n = face_geometry(model.xyz,model.faces)[0]@cam.R.T
    degrees = np.zeros_like(v.z)
    dot = np.einsum("ij,ij->i",n[hit[seen]],v.normal[seen])
    degrees[seen] = np.degrees(np.arccos(dot.clip(-1.,1.)))
    _,mass = offsets.resample(solver.standard.z,solver.standard.valid,shape)
    mean,matched = offsets.readings(solver,shape,(0,2,1,3))
    even,odd = [offsets.readings(solver,shape,pair)[1] for pair in ((0,2),(1,3))]
    conflict = seen&(abs(v.z.astype(float)-mean)>.002)
    windows = dict(areas(shape,cuts.directions(solver,plan)))
    primary = offsets.compare(z,v.z,mean,degrees,seen,v.valid,windows)
    if primary!=study["pairs"]["fans"]["banks"]["shift"]["parts"]:
        raise ValueError("Different original measurements")
    split = offsets.compare(z,even,odd,degrees,seen,v.valid,dict(windows,incompatible=conflict))
    offsets.add_offsets(section,split,v.valid,even,odd,mass,matched)
    report = cuts.sealed(cuts.Cache(cuts.BANK,False),book)
    return dict(pin,report=report,earlier=previous["report"],jaw=probe["export"])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = cuts.HERE if args.check else front.DEST
    result = publish(cuts.read(base/MENU),cuts.read(base/RESERVED),cuts.read(base/PROBE),cuts.read(base/FIT))
    if args.check:
        if result!=cuts.read(base/PIN):
            raise ValueError("Different jaw comparison")
    else:
        cuts.atomic(base/PIN,cuts.encode(result))
    print("Jaw comparison",result["report"])
