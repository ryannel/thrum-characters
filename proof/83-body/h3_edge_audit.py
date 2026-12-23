"""Audit the reloaded rim and local detail against the same pixels on one photo."""
import argparse

import numpy as np
from PIL import Image

from h3_edge_review import experiment, PIN
from h3 import SIZE
from h3_capture_checks import prepare
from h3_depth_pairs import attach, projections
from h3_front_transfer import sample
from h3_sample_audit import sealed
from h3_sample_review import read, read_build, BANK, HOME, HERE, front, atomic, encode, Cache
from h3_range_balance import repeated_depth
from depth.integration.pinned import boundary
from depth.rays import face_geometry
from depth.section import raster_camera
from raster import raster

FILE = "edge-checks.json"
MENU = "edge-study.json"

# Native photo columns, approximate row and image-space slope of the mark.
# The same colour-only selection is used on every field and every export.
LINES = ((650,695,3553,0.),(646,689,3572,-.12),(640,679,3537,.03),(496,534,3496,.15))


def select(green, left, top, line):
    """Choose one dark centre per column within five photo pixels of the guide."""
    start,stop,centre,slope = line
    x = np.arange(start,stop)
    y = np.rint(centre+(x-x.mean())*slope).astype(int)
    a = x-left
    rows = (y-top)[None,:]+np.arange(-5,6)[:,None]
    if (a.min()<0 or a.max()>=green.shape[1] or rows.min()<4 or rows.max()+4>=len(green)):
        raise ValueError("Missing native fold pixels")
    difference = .5*(green[rows-4,a]+green[rows+4,a])-green[rows,a]
    return x,y+difference.argmax(axis=0)-5


def lines(folder):
    with Image.open(folder/"image.png") as original:
        green = np.asarray(original.crop((450,3400,750,3650)).convert("RGB"),float)[:,:,1]
    return [select(green,450,3400,line) for line in LINES]


def readout(field, box, probes):
    """Signed change in vertical normal component with a linear trend removed.

    Report the small-angle equivalent in degrees. No colour enters the
    measurement. A concavity gives a positive response at a narrow line.
    """
    left,top,right,bottom = box
    valid = (np.linalg.norm(field,axis=2)>.8).astype("f")
    def response(x,y,r):
        a = np.broadcast_to(x,(4,len(x)))
        b = y[None,:]+np.array([r,-r,2*r,-2*r])[:,None]
        u = ((a+.5-left)*(field.shape[1]/(right-left))-.5).astype("f")
        v = ((b+.5-top)*(field.shape[0]/(bottom-top))-.5).astype("f")
        values = sample(field,u,v)
        if not np.isfinite(values).all() or np.any(sample(valid,u,v)<1.):
            raise ValueError("Missing direction in a fold probe")
        f = values[...,1].astype(float)
        return round(float(np.median(np.degrees(f[0]-f[1]-.5*(f[2]-f[3])))),4)
    return dict(short=[response(x,y,4) for x,y in probes],
                long=[response(x,y,6) for x,y in probes],
                nearby=[response(x,y+47,4) for x,y in probes])


def shape(reference, mesh, marks, ring, support, native, native_mask, jaw, *, inferred=None):
    """Lock the open banks. A declared outline trial may vary unsupported depths."""
    count = len(reference.xyz)
    if (len(mesh.xyz)<count or not np.array_equal(boundary(mesh.faces,len(mesh.xyz)),ring) or
            not np.array_equal(marks[:count],support) or marks[count:].any() or
            not np.array_equal(native_mask,raster(native.project(mesh.xyz),mesh.faces,*SIZE)[0]>=0)):
        raise ValueError("Changed boundary, support, or native silhouette")
    changed = ring[np.any(mesh.xyz[ring]!=reference.xyz[ring],axis=1)]
    if len(changed):
        if (inferred is None or inferred.dtype!=bool or inferred.shape!=(len(mesh.xyz),) or
                not inferred[changed].all() or marks[changed].any() or
                np.max(abs(native.project(mesh.xyz[changed])[:,:2]-
                           native.project(reference.xyz[changed])[:,:2]))>.001):
            raise ValueError("An open bank moved outside the declared camera rays")
    bridge = mesh.xyz[count-jaw:count,2]
    gaps = bridge[::2]-bridge[1::2]
    if marks[count-jaw:count].any() or not (gaps>0.).all():
        raise ValueError("Invalid under-chin join")
    return dict(boundaryVertices=len(ring),moved=len(changed),nativeChanges=0,
                vertices=len(mesh.xyz),added=len(mesh.xyz)-count,minimumJawMm=round(1000.*float(gaps.min()),5))


def compare(pin, *, study=None, refined=(), regions=None, adjacent=None, inferred=None,
            prior=None, audited=None):
    study = experiment() if study is None else study
    book = read_build(BANK,pin["report"])
    table,v = book["front"],study.trial.view
    if (pin["source"]!=study.pins["image.png"] or pin["source"]!=table["sensors"]["source"] or
            pin["samples"]!=study.pin["samples"] or pin["samples"]!=table["samples"] or
            table["choice"]!=pin["choice"] or pin["baseline"]!=study.pin["report"] or
            set(table["methods"])!=set(pin["methods"])):
        raise ValueError("Mismatched measurements or camera")
    fields,checks = projections(study.solver,v)
    if not np.array_equal(fields["mean"],repeated_depth(study.solver,v)):
        raise ValueError("Different depth mean")
    native = v.camera.resample(SIZE[0]/v.z.shape[1])
    folder = study.solver.folder
    with np.load(folder/"samples/samples.npz",allow_pickle=False) as data:
        test = prepare(folder,data,study.plan,"hand0")
    probes = lines(folder)
    a,b,c,_ = test.box
    mag = test.wide.shape[1]/(c-a)
    hand = native.resample(mag,(a*mag,b*mag))
    measured = {k:readout(field,test.box,probes) for k,field in
                (("whole",test.whole[0]),("tight",test.local[0]),("wide",test.wide),("aligned",test.adjusted))}
    cache = Cache(HOME,False)
    summaries,indices,geometry,local,fans = {},{},{},{},{}
    ref,base,support = front.restore(table["methods"]["follow"])
    ring = boundary(base.faces,len(base.xyz))
    mask = raster(native.project(base.xyz),base.faces,*SIZE)[0]>=0
    reuse = {}
    if prior is not None:
        # Only reuse a completed audit of these exact, immutable original builds.
        original = read_build(BANK,prior["report"])["front"]
        if audited is None:
            raise ValueError("Missing prior measurements")
        complete = read_build(BANK,audited["report"])["front"]
        if complete["pairs"]!=prior or complete["order"]!=original["order"]:
            raise ValueError("Different prior comparison")
        if (regions is not None or adjacent is None or
                original["samples"]!=pin["samples"] or original["sensors"]!=table["sensors"] or
                original["optics"]["camera"]!=table["optics"]["camera"] or
                any(prior[k]!=v for k,v in checks.items()) or
                any(prior["folds"][k]!=v for k,v in measured.items()) or
                prior["probes"]!=[list(s) for s in LINES]):
            raise ValueError("Different camera, samples or comparison probes")
        reuse = original["methods"]
        if (not set(reuse)<set(table["order"]) or
                any(item!=table["methods"][name] for name,item in reuse.items())):
            raise ValueError("Cannot reuse a changed observation or build")
    for key in table["order"]:
        item = table["methods"][key]
        if key in reuse:
            r = prior["methods"][key]
            if (r["build"]!=item["build"] or r["mesh"]!=pin["methods"][key]["mesh"] or
                    r["mesh"]!=table["balance"][key]["mesh"]):
                raise ValueError("Different historical fit")
            indices[key] = dict(build=r["build"],mesh=r["mesh"])
            summaries[key],fans[key] = r,prior["fans"][key]
            if key in prior["geometry"]:
                geometry[key] = prior["geometry"][key]
            measured[key] = prior["folds"][key]
            # Restore the sealed error maps too, including the pair and
            # incident triangle channels added after the initial export.
            checked = complete["methods"][key]
            if checked!=dict(item,quality=checked["quality"],pair=r["pair"],fan=fans[key]["all"]):
                raise ValueError("Different audited comparison or maps")
            item.update(checked)
            continue
        row,mesh,marks = front.restore(item)
        record = pin["methods"][key]
        if (row["glb"]!=record["mesh"] or item["build"]!=record["build"] or
                table["balance"][key]["mesh"]!=record["mesh"]):
            raise ValueError("Different registered surface")
        hit,_,height = v.render(mesh.xyz,mesh.faces)
        if not np.array_equal(hit>=0,study.contact):
            raise ValueError("Changed coverage")
        r = attach(cache,v,hit,height,fields,item,record)
        if adjacent is not None:
            fans[key] = adjacent(cache,key,item,row,mesh,marks,hit,height)
        indices[key] = dict(build=r["build"],mesh=r["mesh"])
        summaries[key] = r
        if key in ("follow","fixed","local","split",*refined):
            allow = None if inferred is None else inferred.get(key)
            geometry[key] = shape(base,mesh,marks,ring,support,native,mask,
                                  ref["diagnostic"]["detail"]["new"],inferred=allow)
        indices_hand,_,_ = raster_camera(hand,hand.project(mesh.xyz),mesh.faces,*test.core.shape[::-1])
        normals = face_geometry(mesh.xyz,mesh.faces)[0] @ v.camera.R.T
        predicted = np.where((indices_hand>=0)[...,None],normals[indices_hand],0.)
        if regions is not None:
            local[key] = regions(row,mesh,normals,predicted)
        measured[key] = readout(predicted,test.box,probes)
        print(key,measured[key]["short"],flush=True)
    stats = dict(report=pin["report"],grid=list(v.z.shape[::-1]),nativePixels=int(np.prod(SIZE)),
                 methods=summaries,geometry=geometry,folds=measured,probes=[list(s) for s in LINES],**checks)
    if local:
        stats["changes"] = local
    if fans:
        stats["fans"] = fans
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
