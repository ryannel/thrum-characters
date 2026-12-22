"""Front-only comparison. Score reloaded GLBs, including previously unseen windows."""
import argparse
from pathlib import Path
import numpy as np
import cv2

import h3_sample_review as review
import h3_capture_checks as controls
import h3_review_detail as detail
import h3_phase_maps as phase
from h3 import SIZE
from h3_capture_fit import range_audit,combine,resize
from h3_front_observe import contradiction
from h3_local import fields
from h3_transfer_review import BANK, HOME, Cache, encode, read_build
from h3_ordered import atomic
from depth.rays import face_geometry


def sealed(cache,record):
    return Path(cache.blob(encode(record),"json")).stem


def native(cache,base,test):
    left,top,right,bottom=test.box
    w,h=right-left,bottom-top
    box=[left,top,w,h]
    depth,normal=fields(cache,*test.local,test.local_mask)
    x,y=base["size"]
    stats=dict(test.stats,box=test.box,native=[w,h],
               pixels=[round(w*682/x),round(h*1023/y)])
    return dict(job=base["job"],source=base["source"],maps=base["maps"],size=base["size"],
                images=dict(nearDepth=depth,nearNormal=normal),window=stats,
                placement=dict(nearDepth=box,nearNormal=box))


def observations(cache,solver,ranges,source):
    items={}
    grid=solver.standard
    n=solver.data["normal1024"]
    for count,label,description in (
        (1,"One offset","Single position. Look for ripples on the face and upper arms."),
        (2,"Two offsets","Average the two measurements of each ray two padding positions apart."),
        (4,"Four offsets","All four estimates at each ray. Same photograph, grid and normal prediction.")):
        z=combine([solver.data["pointmap"+str(i)] for i in (0,2,1,3)[:count]])[:,:,2]
        stats=ranges[str(count)]
        images=phase.make(cache,z,n,stats["fit"][0],grid.camera.scale*len(z)/len(grid.z),resize(grid.valid,z.shape))
        items[{1:"one",2:"two",4:"four"}[count]]=dict(label=label,short="Same photo",note=description,
                       width=z.shape[1],height=len(z),images=images,detail=phase.metrics(stats))
    return dict(order=list(items),items=items,size=list(SIZE),source=source,
                explanation="Triangle slopes use adjacent samples to the right and below. Colour, camera and the whole-frame normal prediction remain fixed. Scores on exported geometry still use the original single-pass fields.")


def score(cache,item,tests,photo,check,*,projection=None):
    token=item["build"]
    row,mesh,_=review.front.restore(item)
    frame=row["frames"][0]
    if frame["job"]!=photo.meta["job"] or any(frame[k]!=x for k,x in photo.view.record().items()):
        raise ValueError("Check original sensor and fitted camera")
    if check and hasattr(photo.view.camera,"inverse_distance"):
        from h3_sensor_file import check as verify_sensor
        verify_sensor(photo.view,item,projection)
    elif check:
        target=np.load(HOME/"work"/row["solver"]/"field.npy",allow_pickle=False)
        view = photo.view
        if projection is not None:
            view = review.front.geometry(view,projection,row["diagnostic"]["excluded"])
            if row["diagnostic"].get("projection")!=view.record()["foreground"]:
                raise ValueError("Wrong boundary in wider checks")
        topology,chart=review.front.verify_geometry(view,mesh,target)
        if topology!=row["stats"]["topology"] or chart!=row["diagnostic"]["chart"]:
            raise ValueError("Different GLB or surface projection")
    normals=face_geometry(mesh.xyz,mesh.faces)[0] @ photo.view.camera.R.T
    result,windows={},{}
    for part,t in tests.items():
        camera=detail.crop_camera(frame,SIZE,t.box,t.mask.shape)
        hit,_,_=detail.raster_camera(camera,camera.project(mesh.xyz),mesh.faces,*t.mask.shape[::-1])
        stats,labels=detail.inspect(t.mask,t.whole[0],t.local[0],hit,normals)
        colors=np.array([[12,19,23],[105,154,151],[255,193,81]],np.uint8)
        ok,png=cv2.imencode(".png",colors[labels][:,:,::-1])
        if not ok:
            raise ValueError("Cannot write label image")
        windows[part]=dict(stats,box=t.box,image=cache.blob(png.tobytes(),"png"))
        visible=hit>=0
        pred=np.zeros((*hit.shape,3))
        pred[visible]=normals[hit[visible]]
        held=t.score(pred,visible)
        a,b=held["raw"],held["aligned"]
        result[part]=dict(count=a["count"],missing=a["missing"],raw=a["within5"],aligned=b["within5"],
                          median=b["median"],p95=b["p95"],cosine=held["detail"]["long"]["cosine"],
                          tilt=round(float(np.linalg.norm(t.rotation)),4),detail=held["detail"])
    qa=read_build(HOME,item["quality"])
    if qa["steps"][token]["Front"]["valid"]!=item["valid"]:
        raise ValueError("Incompatible original audit")
    qa["detail"]={token:windows}
    item["quality"]=sealed(cache,qa)
    return dict(build=token,mesh=row["glb"],regions=result)


def assemble(solver,photo,methods,archive,token,plan,*,check,sample_dir=None):
    src=read_build(BANK,archive)["frames"]["Front"]
    if (src["job"]!=solver.spec["job"] or src["source"]!=plan["image"] or src["maps"]!=plan["maps"]
            or src["size"]!=list(SIZE)):
        raise ValueError("Check registered observation")
    bank=Cache(BANK,False)
    cache=Cache(HOME,False)
    # Open only after the fit and publication of each model.
    directory=solver.folder/"samples" if sample_dir is None else sample_dir
    with np.load(directory/"samples.npz",allow_pickle=False) as data:
        tests={k:controls.prepare(solver.folder,data,plan,k) for k in detail.REGIONS}
    frames={"Front "+v[1]:native(bank,src,tests[k]) for k,v in detail.REGIONS.items()}
    crop=sealed(bank,dict(schema=1,frames=frames,samples=token))
    wider={}
    for key,item in methods.items():
        wider[key]=score(cache,item,tests,photo,check)
        print(key,"wider",[(part,round(100*t["aligned"]/t["count"],2),t["cosine"])
                           for part,t in wider[key]["regions"].items()],flush=True)
    records=range_audit(solver.data,solver.standard)
    inputs=observations(bank,solver,records,src["source"])
    choice="confirm"
    limits=[contradiction(photo.view,margin=e) for e in (0.,.001)]
    result=dict(schema=1,subject="orla",studies=dict(orbitSelected=archive,orbitSelectedDetail=crop),
                front=dict(archive=archive,job=solver.spec["job"],order=list(methods),choice=choice,methods=methods,
                           wider=wider,samples=token,sensors=inputs,rangeChecks=records,contradictions=limits))
    report=sealed(bank,result)
    return dict(schema=1,report=report,archive=archive,run=choice,samples=token,
                input=plan["image"],controls=crop)


def combined(name="feather",check=False):
    evidence=assemble(*review.build(name),check=check)
    if check and evidence!=review.read(review.HERE/(name+"-samples.json")):
        raise ValueError("Saved front evidence has changed")
    atomic(review.front.DEST/(name+"-samples.json"),encode(evidence))
    print("http://127.0.0.1:5204/sculpt/?walk="+evidence["report"]+"&run="+evidence["run"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    combined(check=cli.parse_args().check)
