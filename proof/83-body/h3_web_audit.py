"""Check the reloaded hand geometry against independent rays and along the contacts."""
import argparse

import cv2
import numpy as np

from h3_web_review import fit,diagonal,control,read,HERE,front,atomic,encode,PIN,LABELS
from h3_chin_audit import stats, turns
from h3_capture_checks import REGIONS, prepare, calibrate
from h3_front_observe import angle
from h3_range_balance import repeated_depth
from h3_tangent_audit import (audit as previous, compare, face_geometry, changes, SIZE,
                              crop_camera, raster_camera)
from sculpt.surface import unit, Surface

FILE = "web-checks.json"
MENU = "web-study.json"


def sample_grid(tight,test,outer,shape):
    """Test different pixel centres. Keep chord endpoints in the reserved blocks."""
    a,b,c,d = test.box
    i,j,k,l = outer
    h,w = shape
    y,x = np.indices(shape)
    u = ((x+.5)*(k-i)/w+i-a)*tight.shape[1]/(c-a)-.5
    v = ((y+.5)*(l-j)/h+j-b)*tight.shape[0]/(d-b)-.5
    def at(field):
        return cv2.remap(field.astype("f"),u.astype("f"),v.astype("f"),cv2.INTER_LINEAR)
    within = at(test.core)>.999
    # Stay a quarter of a tight pitch away from coincident centres. The
    # two predictions still come from the same colour photograph.
    eligible = ((u-np.rint(u))**2+(v-np.rint(v))**2>.25**2)&(at(test.inner)>.999)
    for axis in (0,1):
        for delta in (-6,-3,3,6):
            eligible &= np.roll(within,delta,axis=axis)
    eligible[:6] = eligible[-6:] = False
    eligible[:,:6] = eligible[:,-6:] = False
    if not eligible.any():
        raise ValueError("No centres left on the second sensor grid")
    return unit(at(tight)),eligible


def wider(study,name,arrays,test):
    v = study.trial.view
    key = "held"+REGIONS[name][0]
    outer = study.plan["jobs"][key]["box"]
    raw = unit(arrays[key])
    rotation,_ = calibrate(test.whole[0],test.wide,test.mask)
    aligned = raw@rotation.T
    tight = study.fields[name][0]
    ref,use = sample_grid(tight,test,outer,raw.shape[:2])
    frame = dict(shape=v.z.shape,camera=v.camera.record())
    cam = crop_camera(frame,SIZE,outer,raw.shape[:2])
    def measure(mesh):
        hit,_,_ = raster_camera(cam,cam.project(mesh.xyz),mesh.faces,*raw.shape[:2][::-1])
        plane = np.zeros_like(aligned)
        plane[hit>=0] = face_geometry(mesh.xyz,mesh.faces[hit[hit>=0]])[0]@cam.R.T
        seen = use&(hit>=0)
        record = changes(ref,aligned,plane,use)
        record.update(count=int(use.sum()),seen=int(seen.sum()))
        for label,target in (("raw",raw),("aligned",aligned)):
            err = angle(plane[seen],target[seen])
            record[label] = dict(within=int((err<=5.).sum()),degrees=np.percentile(err,[50,90]).round(6).tolist())
        return record
    return measure


def scan(v,lines,tight,test):
    """Measure 1/4-pitch steps on a different raster from the 3/8 fit."""
    scale = 16
    offsets = np.array([-2.,-1.,-.5,-.25,.25,.5,1.,2.])
    setup = []
    for line in lines:
        x,y,xy = fit.parallel(line,scale,offsets,4,2)
        def field(normals):
            d = fit.read(normals,xy.reshape(-1,2),v.z.shape,test.box)
            length = np.linalg.norm(d,axis=1)
            if np.any(length<=1.e-6):
                raise ValueError("Missing direction beside a finger")
            return unit(d).reshape(*x.shape,3),length.reshape(x.shape)
        (one,a),(two,b) = field(tight),field(test.adjusted)
        clear = np.minimum(a,b)>.75
        # Both endpoints of the second check must have strong directions
        # before normalization. Keep mixed pixels in the original total.
        setup.append((x,y,one,two,(clear[:,1:]&clear[:,:-1]).ravel()))
    def measure(patch):
        axes = patch.axes()
        result = []
        for x,y,one,two,clear in setup:
            hit,bc = fit.raster(v.camera,patch.xyz,patch.faces,scale,x,y)
            if (hit<0).any():
                raise ValueError("Missing surface near contact")
            faces = patch.faces[hit.ravel()]
            planes = face_geometry(patch.xyz,faces)[0]@v.camera.R.T
            w = bc.reshape(-1,2)
            blend = np.column_stack((1.-w.sum(axis=1),w))
            shading = unit(np.einsum("ni,nij->nj",blend,axes[faces]))@v.camera.R.T
            def inspect(values):
                surface = values.reshape(one.shape)
                total = stats(surface,one,two)
                jumps = turns(surface)-np.maximum(turns(one),turns(two))
                return dict(total,clear=int(clear.sum()),clearLarge=int((jumps[clear]>5.).sum()))
            result.append(dict(planes=inspect(planes),clay=inspect(shading)))
        return result
    return measure


def audit(study,pin,reserved):
    check = previous(study,pin)
    _,old,support = control(study,"broad","shared")
    v,mask = study.trial.view,study.contact
    mean = repeated_depth(study.solver,v)
    count = int(mask.sum())
    points = v.camera.project(old.xyz)[:,:2]
    all_lines = [line for line,_ in study.paths]
    fixed = fit.distance(all_lines,points)>=5.
    hands = {}
    folder = study.solver.folder
    with np.load(folder/"samples/samples.npz",allow_pickle=False) as data:
        for name in ("hand0","hand1"):
            lines = [line for line,note in study.paths if note["part"]==name]
            test = prepare(folder,data,study.plan,name)
            trace = scan(v,lines,study.fields[name][0],test)
            wide = wider(study,name,data,test)
            near = fit.distance(lines,points)<8.
            ids,t = np.unique(old.faces[near[old.faces].any(axis=1)],return_inverse=True)
            hands[name] = (trace,wide,ids,t.reshape(-1,3))
    y,x = np.nonzero(mask&v.valid)
    take = fit.distance(all_lines,np.column_stack((x,y)))<7.
    y,x = y[take],x[take]
    def inspect(cache,key,item,row,mesh,marks,hit,height):
        stats = check(cache,key,item,row,mesh,marks,hit,height)
        if key not in ("shared",*LABELS):
            return stats
        if (not np.array_equal(old.faces,mesh.faces) or not np.array_equal(support,marks) or
                not np.array_equal(old.xyz[fixed],mesh.xyz[fixed])):
            raise ValueError("A change outside the finger contacts")
        changed = np.any(mesh.xyz!=old.xyz,axis=1)
        if key=="anchored" and changed[:count].any():
            raise ValueError("Original heights moved")
        if key!="shared":
            report = row["diagnostic"]["detail"]
            if report["edited"]!=int(changed.sum()) or report["method"]!=key:
                raise ValueError("Different adjustment on export")
        note = dict(changed=int(changed.sum()),hands={})
        for name,(trace,wide,ids,tri) in hands.items():
            patch = Surface(mesh.xyz[ids],tri,mesh.prior[ids])
            note["hands"][name] = dict(traces=trace(patch),wider=wide(mesh))
        n = face_geometry(mesh.xyz,mesh.faces[hit[y,x]])[0]@v.camera.R.T
        ok = angle(n,v.normal[y,x])<=5.
        first = abs(height[y,x].astype(float)-v.z[y,x])<=.001
        repeated = abs(height[y,x].astype(float)-mean[y,x])<=.001
        note["rays"] = dict(count=len(y),normal=int(ok.sum()),depth=int(first.sum()),
                            repeat=int(repeated.sum()),both=int((first&ok).sum()),
                            common=int((first&repeated&ok).sum()))
        note["reserved"] = reserved["methods"][key]["fingers"]
        for field in ("planes","clay"):
            runs = [r[field] for hand in note["hands"].values() for r in hand["traces"]]
            note[field] = {k:sum(r[k] for r in runs) for k in ("pairs","large","count","within","clear","clearLarge")}
        stats["fingers"] = note
        print(key,note["planes"],note["clay"],note["rays"],flush=True)
        return stats
    return inspect


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    study = diagonal.experiment()
    pin = read(base/PIN)
    result,paper = compare(pin,study=study,refined=("cycle","corner","linear","tangent","shared",*LABELS),
                           adjacent=audit(study,pin,read(base/"web-reserve.json")))
    for name in LABELS:
        ref,trial = (result["fans"][k]["blend"] for k in ("shared",name))
        if any(ref[t]!=trial[t] for t in ("head","foot0","foot1")):
            raise ValueError("Changed a distant fold")
    if args.check:
        if result!=read(HERE/FILE) or paper!=read(HERE/MENU):
            raise ValueError("Different finger audit")
    else:
        atomic(front.DEST/FILE,encode(result))
        atomic(front.DEST/MENU,encode(paper))
    print("http://127.0.0.1:5204/sculpt/?walk="+paper["report"]+"&run="+paper["choice"])
