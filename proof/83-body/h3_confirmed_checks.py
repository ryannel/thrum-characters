"""Show where the two depth observations conflict and test the newly steep turns."""
import argparse

import numpy as np

from h3 import SIZE
from h3_sample_review import read, read_build, BANK, HERE, HOME, front, atomic, encode, Cache
from h3_sample_audit import sealed
from h3_capture_checks import prepare
from h3_front_observe import angle, unit
from h3_jaw_fit import at
from h3_confirmed_review import experiment, PIN
from h3_depth_pairs import attach, projections
from h3_range_balance import repeated_depth
from depth.rays import face_geometry
from raster import raster

FILE = "confirmed-checks.json"
MENU = "confirmed-study.json"


def steep(study, fields):
    """Post hoc comparisons, selected on whole-frame errors, never on a crop score."""
    y,x = np.ogrid[:study.chart.z.shape[0],:study.chart.z.shape[1]]
    regions = dict(eyes=("head",(y>178)&(y<230)&(x>601)&(x<755)),
                   mouth=("head",(y>=275)&(y<310)&(x>600)&(x<769)),
                   hand0=("hand0",x<275),hand1=("hand1",x>1050),
                   foot0=("foot0",(y>1800)&(x>682)),foot1=("foot1",(y>1800)&(x<682)))
    selected = (fields["midpoints"]["degrees"]<=25)&(fields["bends"]["degrees"]>25)
    result = {}
    with np.load(study.solver.folder/"samples/samples.npz",allow_pickle=False) as arrays:
        tests = {k:prepare(study.solver.folder,arrays,study.plan,k) for k in study.fields}
    for name,(part,region) in regions.items():
        t = tests[part]
        mask = selected & region
        rows,cols = np.nonzero(mask)
        shape = mask.shape
        def sample(a):
            return at(a,cols[:,None],rows[:,None],shape=shape,box=t.box)[:,0]
        if len(rows)==0 or not (sample(np.ones_like(t.core,"f"))>.999).all():
            raise ValueError("Check geometry of conflict window")
        wide = unit(sample(t.wide))
        aligned = unit(sample(t.adjusted))
        tight = unit(sample(study.fields[part][0]))
        def median(a,b):
            return round(float(np.median(angle(a,b))),4)
        readings = {}
        for key,source in fields.items():
            n = source["axes"][mask]
            readings[key] = dict(raw=median(n,wide),aligned=median(n,aligned),tight=median(n,tight),
                                 original=median(n,study.trial.view.normal[mask]))
        result[name] = dict(n=len(rows),tightToWide=median(tight,aligned),methods=readings)
    return result


def compare(pin):
    study = experiment()
    book = read_build(BANK,pin["report"])
    table = book["front"]
    v = study.trial.view
    if (pin["source"]!=study.pins["image.png"] or pin["source"]!=table["sensors"]["source"] or
            pin["samples"]!=study.pin["samples"] or pin["samples"]!=table["samples"] or
            table["choice"]!=pin["choice"] or pin["baseline"]!=study.pin["report"] or
            set(table["methods"])!=set(pin["methods"])):
        raise ValueError("Mismatched measurements or camera")
    fields,checks = projections(study.solver,v)
    if not np.array_equal(fields["mean"],repeated_depth(study.solver,v)):
        raise ValueError("Depth mean changed")
    native = v.camera.resample(SIZE[0]/v.z.shape[1])
    cache = Cache(HOME,False)
    summaries,indices,probes = {},{},{}
    reference = None
    for key in table["order"]:
        item = table["methods"][key]
        row,mesh,support = front.restore(item)
        record = pin["methods"][key]
        if (row["glb"]!=record["mesh"] or item["build"]!=record["build"] or
                table["balance"][key]["mesh"]!=record["mesh"]):
            raise ValueError("Different registered surface")
        hit,_,height = v.render(mesh.xyz,mesh.faces)
        if not np.array_equal(hit>=0,study.contact):
            raise ValueError("Changed coverage")
        r = attach(cache,v,hit,height,fields,item,record)
        indices[key] = dict(build=r["build"],mesh=r["mesh"])
        summaries[key] = r
        if key in ("follow","midpoints","bends","bounded"):
            native_mask = raster(native.project(mesh.xyz),mesh.faces,*SIZE)[0]>=0
            if reference is None:
                reference = native_mask,mesh,support
            baseline,base,saved = reference
            if (mesh.faces.shape!=base.faces.shape or not np.array_equal(support,saved)):
                raise ValueError("Changed triangle count or support")
            shift = native.project(mesh.xyz)[:,:2]-native.project(base.xyz)[:,:2]
            r["native"] = dict(changed=int((native_mask!=baseline).sum()),
                maxShiftPx=round(float(np.abs(shift).max()),8),
                facesChanged=int(np.any(mesh.faces!=base.faces,axis=1).sum()))
            good = v.valid&(hit>=0)
            axes = face_geometry(mesh.xyz,mesh.faces)[0][hit]
            degrees = np.full(v.valid.shape,np.nan)
            degrees[good] = angle(axes[good],v.normal[good])
            probes[key] = dict(degrees=degrees,axes=axes)
        print(key,r["pair"],r["conflicts"],flush=True)
    stats = dict(report=pin["report"],grid=list(v.z.shape[::-1]),nativePixels=int(np.prod(SIZE)),
                 methods=summaries,steep=steep(study,probes),**checks)
    report = sealed(Cache(BANK,False),dict(book,front=dict(table,pairs=stats)))
    return stats,dict(pin,report=report,methods=indices)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    measurements,paper = compare(read(base/PIN))
    if args.check:
        if measurements!=read(base/FILE) or paper!=read(base/MENU):
            raise ValueError("Registered comparison changed")
    else:
        atomic(base/FILE,encode(measurements))
        atomic(base/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
