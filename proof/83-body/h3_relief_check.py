"""What reached Orla’s exported triangles? Use the photograph to choose probes."""
import argparse
from dataclasses import replace

import numpy as np
from PIL import Image
from scipy import ndimage

from h3 import SIZE
from h3_sample_review import start,front,read_build,BANK,read,HERE,atomic,encode,read_front,Cache
from h3_sample_audit import sealed
from h3_capture_checks import prepare
from h3_front_bias import bend,contrast,compare_spots
from h3_front_observe import angle,unit,contradiction
from h3_front_resolution import summary
from h3_native_audit import at_pixels
from h3_window_audit import core_pixels
from h3_capture_fit import resize
from h3_review_detail import crop_camera,raster_camera
from depth.rays import face_geometry

PIN=HERE/"feather-relief.json"
LIDS={"leftUpper":(2675,847),"leftLower":(2675,870),"rightUpper":(2976,845),"rightLower":(2976,869)}


def spots(path,box):
    """The earlier forehead rule, kept fixed in photo pixels."""
    a,b,c,d=box
    with Image.open(path) as image:
        p=np.asarray(image.crop(box).convert("RGB").resize((768,1024),Image.Resampling.BOX)).astype(float)
    ring=contrast(p,5)
    y,x=np.indices(p.shape[:2])
    xx,yy=(x+.5)*(c-a)/p.shape[1]+a,(y+.5)*(d-b)/p.shape[0]+b
    area=(xx>2600)&(xx<3030)&(yy>450)&(yy<645)
    score=ring[:,:,1]
    hot=ring[:,:,1]-ring[:,:,0]
    return area&(score>7)&(hot>1)&(score==ndimage.maximum_filter(score,9))


def eyelids(field,box,control):
    """Median change in visible triangle direction on 11 vertical 12-pixel chords."""
    rows={}
    for name,(x,y) in LIDS.items():
        def gather(a):
            p=np.stack([unit(at_pixels(a,box,i,[y-6,y+6])) for i in range(x-5,x+6)])
            return p[:,0],p[:,1]
        a,b=gather(field)
        c,d=gather(control)
        u=b-a
        v=d-c
        denom=np.linalg.norm(u)*np.linalg.norm(v)
        rows[name]=dict(degrees=round(float(np.median(angle(a,b))),4),
                        control=round(float(np.median(angle(c,d))),4),
                        cosine=round(float(np.sum(u*v)/denom),5) if denom>1.e-10 else 0.)
    return rows


def compare_height(v,mesh,other):
    hit,_,z=v.render(mesh.xyz,mesh.faces)
    hit=v.valid&(hit>=0)
    def score(a):
        err=z[hit]-a[hit]
        return dict(covered=summary(err),within1=int((np.abs(err)<=.001).sum()),
                    within5=int((np.abs(err)<=.005).sum()),within20=int((np.abs(err)<=.020).sum()))
    return dict(valid=int(v.valid.sum()),missing=int((v.valid&~hit).sum()),original=score(v.z),offset=score(other))


def spot_signal(z):
    """Signed local relief in µm. A quadratic height field gives zero."""
    return (.25*contrast(z,6)-contrast(z,3))*1.e6


def examine(item,photo,other,test,selection):
    row,mesh,_=front.restore(item)
    frame=row["frames"][0]
    if any(frame[k]!=x for k,x in photo.view.record().items()):
        raise ValueError("Check the locked front camera")
    cam=crop_camera(frame,SIZE,test.box,test.mask.shape)
    hit,_,z=raster_camera(cam,cam.project(mesh.xyz),mesh.faces,*test.mask.shape[::-1])
    normals=face_geometry(mesh.xyz,mesh.faces)[0] @ photo.view.camera.R.T
    valid=hit>=0
    if not core_pixels(valid,16)[selection].all():
        raise ValueError("Missing spot control")
    a=np.where(valid[:,:,None],normals[hit],0.)
    z=z.astype(float)
    relief=spot_signal(z)
    height=compare_height(photo.view,mesh,other)
    if height["original"]["within1"]!=item["depth"][0]:
        raise ValueError("Changed original depth agreement")
    return dict(build=item["build"],mesh=row["glb"],height=height,
                spots=compare_spots(relief,selection),bend=compare_spots(bend(a),selection),
                eyes=eyelids(a,test.box,test.adjusted))


def audit(pin):
    solver,pins,_,token,plan=start("feather")
    if token!=pin["samples"] or plan["image"]!=pin["input"]:
        raise ValueError("Different capture")
    book=read_build(BANK,pin["report"])
    report=book["front"]
    if report["samples"]!=token or report["sensors"]["source"]!=plan["image"]:
        raise ValueError("Check probe source and held windows")
    photo=read_front(solver.spec)
    with np.load(solver.folder/"samples/samples.npz",allow_pickle=False) as data:
        test=prepare(solver.folder,data,plan,"head")
    candidates=spots(solver.folder/"image.png",test.box)
    # One dark mark near the silhouette lacks the 16-pixel stencil.
    # Decide support from the two sensor masks, before opening any mesh.
    selected=candidates&core_pixels(test.mask,16)
    depth,(scale,bias)=solver.average
    other=(resize(depth,photo.view.z.shape).astype(float)*scale+bias).astype("f")
    methods={}
    for method in report["order"]:
        item=report["methods"][method]
        result=examine(item,photo,other,test,selected)
        print(method,result["spots"]["centre"],result["spots"]["nearby"]["median"],
              [row["degrees"] for row in result["eyes"].values()],result["height"]["offset"]["within1"],flush=True)
        methods[method]=result
    offsets=[contradiction(replace(photo.view,z=other),margin=e) for e in (0.,.001)]
    result=dict(report=pin["report"],image=pins["image.png"],methods=methods,proposed=int(candidates.sum()),
                selectedXY=np.argwhere(selected)[:,::-1].tolist(),box=test.box,lids={k:list(v) for k,v in LIDS.items()},
                offsetChecks=offsets)
    review=publish(pin,book,result)
    print("http://127.0.0.1:5204/sculpt/?walk="+review["report"]+"&run="+review["run"])
    return dict(result,review=review)


def publish(pin,book,result):
    """Keep earlier reports immutable. Match each probe to the measured file."""
    table=book["front"]
    if (pin["report"]!=result["report"] or pin["input"]!=result["image"]
            or table["choice"]!=pin["run"] or set(result["methods"])!=set(table["order"])):
        raise ValueError("Check the probe study")
    for k,item in result["methods"].items():
        if (item["build"]!=table["methods"][k]["build"] or item["mesh"]!=table["wider"][k]["mesh"]
                or item["spots"]["centre"]["n"]!=len(result["selectedXY"])
                or item["height"]["original"]["within1"]!=table["methods"][k]["depth"][0]):
            raise ValueError("Check probes against the exported surface")
    key=sealed(Cache(BANK,False),dict(book,front=dict(table,relief=result)))
    return dict(schema=1,report=key,run=pin["run"],archive=pin["archive"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result=audit(read(HERE/"feather-samples.json"))
    if args.check and read(PIN)!=result:
        raise ValueError("Different local probe results")
    atomic(front.DEST/PIN.name,encode(result))
