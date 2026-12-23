"""Audit relief measured along the two grid axes on reserved blocks of the same photo."""
import argparse

import numpy as np
from PIL import Image

import h3_front_sections as cuts
from h3_front_observe import angle, unit
from h3_native_audit import at_pixels

RECORD = "section-checks.json"
SURFACES = ("body","scalp","guardedshift")


def eye_locations(path,locations):
    """Keep the original two upper-lid sites. Find the lower margin from colour alone."""
    points = {}
    with Image.open(path) as image:
        if image.size!=tuple(cuts.SIZE):
            raise ValueError("Check native photograph")
        for side in ("left","right"):
            x,y = locations[side+"Lower"] # historical name, upper lid's free margin
            a,b = locations[side+"Upper"] # upper lid crease
            if a!=x or b>=y:
                raise ValueError("Check upper lid sites")
            points[side+"Crease"] = (a,b)
            points[side+"Upper"] = (x,y)
            # At the two fixed pupil columns, find the steep rise from
            # the lower edge of the iris to the pink margin of the lid.
            top = y+36
            band = np.asarray(image.crop((x-5,top,x+6,top+24)).convert("RGB"),float)
            red = np.median(band[...,0],axis=1)
            change = np.gradient(red)[1:-1]
            if change.max()<10:
                raise ValueError("Revisit eye landmarks on this exposure")
            points[side+"Lower"] = (x,int(top+1+np.argmax(change)))
    return points


def bend(normal,box,x,y):
    # Eleven vertical 12-photo-pixel chords. This is the archived turn measure.
    marks = np.stack([unit(at_pixels(normal,box,j,[y-6,y+6])) for j in range(x-5,x+6)])
    return round(float(np.median(angle(marks[:,0],marks[:,1]))),4)


def relief(slope,z,k):
    """Integrate each side from the same height. Output signed metres above the chord."""
    v = np.asarray(slope,float)
    if v.ndim!=2 or len(v)!=len(z) or v.shape[1]<3 or not v.shape[1]%2:
        raise ValueError("Expected an odd-length set of samples per ray")
    d = .5*(v[:,1:]+v[:,:-1])
    half = d.shape[1]//2
    a,b = -d[:,:half].sum(axis=1),d[:,half:].sum(axis=1)
    if k==0.:
        return -.5*(a+b)
    return (.5/k)*(1.-k*z)*(np.expm1(-k*a)+np.expm1(-k*b))


def grade(reference,other,surfaces):
    """Score only where the two fields independently predict a similar signed turn."""
    agree = ((np.minimum(abs(reference),abs(other))>=.0001)&(reference*other>0.)
             &(abs(reference)<=2.*abs(other))&(abs(other)<=2.*abs(reference)))
    quiet = (abs(other)<.000025)&(abs(reference)<.000025)
    def score(p):
        error = abs(p-other)*1.e6
        m = p[agree]/other[agree]
        return dict(same=int((m>0.).sum()),similar=int(((m>=.5)&(m<=2.)).sum()),
                    ratio=round(float(np.median(m)),4) if len(m) else None,
                    medianUm=round(float(np.median(error[agree])),3) if len(m) else None,
                    allMedianUm=round(float(np.median(error)),3),
                    strongOnQuiet=int((abs(p[quiet])>=.0001).sum()))
    return dict(valid=len(reference),repeated=int(agree.sum()),quiet=int(quiet.sum()),
                methods={key:score(p) for key,p in surfaces.items()})


def samples(cam,field,wide,control,hits,regions,radius):
    """Both axes, in a single held 96-pixel block. Avoid cuts, grazes and invalid centres."""
    h,w = control.mask.shape
    valid = control.mask.copy()
    for inside in regions.values():
        valid &= inside
    y,x = np.nonzero(valid)
    xy = np.column_stack((x,y))
    fields = []
    for n in (field,wide):
        d,ok = cuts.derivatives(cam,xy,unit(n[y,x].astype(float)))
        valid[y[~ok],x[~ok]] = False
        grad = np.zeros((h,w,2))
        grad[y,x] = d
        fields.append(grad)
    y,x = np.nonzero(control.inner&valid)
    dist = np.arange(-radius,radius+1)
    shots = []
    for axis,step in enumerate((1,w)):
        index = (x+y*w)[:,None]+step*dist
        index = index[valid.ravel()[index].all(axis=1)]
        z = hits["guardedshift"].ravel()[index[:,radius]]
        rows = [relief(d[...,axis].ravel()[index],z,cam.inverse_distance) for d in fields]
        for grid in hits.values():
            values = grid.ravel()[index]
            rows.append(values[:,radius]-.5*(values[:,0]+values[:,-1]))
        shots.append(np.column_stack(rows))
    return np.vstack(shots)


def inspect_camera(cam,mesh,shape,rim):
    uv = cam.project(mesh.xyz)
    tri,_,height = cuts.raster_camera(cam,uv,mesh.faces,*shape[::-1])
    safe = (tri>=0)&~cuts.guard(uv[:,:2],rim,shape)
    return tri,height.astype(float),safe


def measure(pin=None,methods=SURFACES):
    if pin is None:
        pin = cuts.read(cuts.HERE/cuts.PIN)
    study = cuts.read_build(cuts.BANK,pin["report"])["front"]
    solver,pins,_,token,plan = cuts.start("feather")
    if (study["choice"] not in methods or study["samples"]!=token or
            study["relief"]["image"]!=pins["image.png"] or pin["source"]!=pins["image.png"]):
        raise ValueError("Use the revised front alone")
    points = eye_locations(solver.folder/"image.png",study["relief"]["lids"])
    fields = cuts.directions(solver,plan)
    eyes = {k:dict(photo=list(loc),turnDeg={}) for k,loc in points.items()}
    models,meshes = {},{}
    for key in methods:
        row,mesh,_ = cuts.front.restore(study["methods"][key])
        if row["glb"]!=pin["methods"][key]["mesh"] or row["frames"][0]["camera"]!=study["optics"]["camera"]:
            raise ValueError("Different GLB or camera")
        models[key] = (mesh,cuts.boundaries(mesh))
        meshes[key] = row["glb"]
    results = {}
    with np.load(solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        for name,(field,_,box) in fields.items():
            c = cuts.prepare(solver.folder,data,plan,name)
            frame = row["frames"][0]
            cam = cuts.crop_camera(frame,cuts.SIZE,box,c.mask.shape)
            hits,regions = {},{}
            for key,(mesh,rim) in models.items():
                tri,hits[key],regions[key] = inspect_camera(cam,mesh,c.mask.shape,rim)
                if name=="head":
                    n = cuts.face_geometry(mesh.xyz,mesh.faces)[0]@cam.R.T
                    planes = np.where((tri>=0)[...,None],n[tri],0.)
                    for label,site in eyes.items():
                        x,y = site["photo"]
                        deg = bend(planes,box,x,y)
                        if label.endswith("Upper"):
                            old = study["relief"]["methods"][key]["eyes"][label[:-5]+"Lower"]["degrees"]
                            if abs(deg-old)>.0002:
                                raise ValueError("Different original eyelid measurement")
                        site["turnDeg"][key] = deg
                        for kind,normals in (("close",field),("wider",c.adjusted)):
                            site["turnDeg"][kind] = bend(normals,box,x,y)
            region = {}
            for radius in (2,4,6):
                a = samples(cam,field,c.adjusted,c,hits,regions,radius)
                region[str(2*radius)] = grade(a[:,0],a[:,1],dict(zip(methods,a[:,2:].T,strict=True)))
            results[name] = dict(pitchMm=round(1000./cam.scale,6),spans=region)
            print(name,region["8"]["repeated"],{k:m["similar"] for k,m in region["8"]["methods"].items()},flush=True)
    return dict(schema=1,source=pin["source"],samples=token,meshes=meshes,eyes=eyes,regions=results)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = measure()
    if args.check:
        if measured!=cuts.read(cuts.HERE/RECORD):
            raise ValueError("Different local relief")
    else:
        cuts.atomic(cuts.front.DEST/RECORD,cuts.encode(measured))
    print(measured["eyes"])
