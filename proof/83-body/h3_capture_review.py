"""One direct photograph, one hollow shell per solver, strictly common score rays."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from h3_capture_front import bundle, read_front, solve, DEFAULTS, HEIGHT, HERE, RAW, digest, read
from h3_sensors import boxes
from h3_review_detail import REGIONS
from h3_front_branch import export, verify_geometry, restore
from h3_transfer_review import BANK, HOME, prior, quality, Cache, key, read_build, publish, encode, code
from h3_ordered import atomic
from h3_sequence import frames_for
from depth.rays import face_geometry

DEST = RAW.parent / "front"


def windows(job,shape):
    with np.load(RAW/job/"fields.npz",allow_pickle=False) as fields:
        rects = boxes((5632,8448),fields["pose"])
    native = {k:rects[s] for k,(s,_) in REGIONS.items()}
    native["torso"] = read(RAW/job/"fields.json")["regions"]["_crop"]["box"]
    scale = np.tile(np.array(shape[::-1])/[5632,8448],2)
    return {k:np.ceil(np.array(box)*scale-.5).astype(int).tolist() for k,box in native.items()}


def classify(cache, token, photo, archive, method):
    """Read the actual GLB. No fit-specific field is allowed as a target."""
    row,mesh,_ = restore(dict(build=token))
    v = photo.view
    if row["frames"][0]["job"]!=photo.meta["job"] or any(
            row["frames"][0][k]!=x for k,x in v.record().items()):
        raise ValueError("Reference or camera changed")
    scores = quality.checks.measure(mesh,[v],quality.DEPTH[-1],quality.NORMAL[-1])
    if scores != row["stats"]["views"]:
        raise ValueError("Reloaded geometry changed")
    hit,_,z = v.render(mesh.xyz,mesh.faces)
    normals,_ = face_geometry(mesh.xyz,mesh.faces)
    data,counts = quality.classify(v,hit,z,normals,scores["Front"])
    ok,png = cv2.imencode(".png",data,[cv2.IMWRITE_PNG_COMPRESSION,6])
    if not ok:
        raise ValueError("Could not encode residuals")
    stats = dict(counts,image=cache.blob(png.tobytes(),"png"))
    regions = {k:quality.window_counts(data,v.valid,b)
               for k,b in windows(photo.meta["job"],data.shape).items()}
    review = dict(schema=1,report=archive,run=method,depthMm=[round(n*1000) for n in quality.DEPTH],
                  normalDeg=list(quality.NORMAL),steps={token:dict(Front=stats)},
                  windows={token:dict(Front=regions)},first=quality.review_state([row]))
    qa = Path(cache.blob(encode(review),"json")).stem
    return dict(counts,build=token,quality=qa,label=row["label"],note=row["note"],
                first=review["first"],outline=scores["Front"]["iou"],
                triangles=row["stats"]["topology"]["triangles"])


def geometry(view, projection, excluded=0):
    """Describe only the fit. Scoring always uses the untouched input view."""
    from dataclasses import replace
    if (projection.shape!=view.z.shape or projection.dtype!=bool or
            (projection&~view.foreground).any() or int((view.valid&~projection).sum())!=excluded):
        raise ValueError("Check original projection and declared exclusions")
    return replace(view,foreground=projection,valid=view.valid&projection)


def build(cache,photo,frame,pins,evidence,method,archive,*,solver=solve,trial=None,projection=None,excluded=0):
    label,note = DEFAULTS[method] if trial is None else trial["description"]
    args = dict(method=method,inputs=pins,frame=frame,code=code(),
                adapter=digest(HERE/"h3_capture_front.py"),export=digest(HERE/"h3_front_branch.py"))
    if trial is not None:
        args["additional"] = trial["dependencies"]
    elif solver is not solve:
        raise ValueError("A new fit requires its own inputs and solver signature")
    if projection is not None:
        # Keep the original camera, frame, measurement domain and test silhouette.
        # A proposed outline must declare any measured misses in advance.
        v = photo.view
        from dataclasses import replace
        from h3_front_branch import Surface, compare
        proposed = replace(photo,view=geometry(v,projection,excluded))
        args.update(projection=proposed.view.record()["foreground"],scoring=digest(HERE/"h3_capture_review.py"))

    def write(path):
        if projection is None:
            return export(path,photo,frame,method,solver)
        record = export(path,proposed,frame,method,solver)
        model,_ = Surface.reload(path/"surface.glb")
        record["stats"]["views"] = quality.checks.measure(model,[v],quality.DEPTH[-1],quality.NORMAL[-1])
        diagnostic = record["diagnostic"]
        diagnostic["projection"] = args["projection"]
        diagnostic["excluded"] = excluded
        diagnostic["stage"]["after"] = compare(v,model)
        return record

    folder,row = cache.stage("Hollow "+method,args,write)
    glb = cache.blob(cache.read(folder/"surface.glb"),"glb")
    record = dict(schema=1,subject="orla-front",title="Orla · Front",task="3.1",
                  stage="first-"+method+"-"+folder.name[:16],label=label,note=note,parent=None,
                  settings=dict(factor=2,method=method),inputs={frame["job"]:pins["image.png"]},
                  decision="Front study. No later camera or approval. Fit assessed against original fields.",
                  scale=f"{HEIGHT:g} m design height",rights="Private adult character study",
                  absolute=False,units="m",span=HEIGHT,step=1/photo.view.camera.scale,
                  calibration=key([frame]),registration=key([photo.view.record()]),solver=folder.name,
                  check=key(row),glb=glb,source="Predicted fields",frames=[frame],
                  sequence=dict(profile=method,index=1,total=1,family=folder.name,
                                reference=evidence["view"],control=[]),**row)
    token = publish(cache,record)
    result = classify(cache,token,photo,archive,method)
    print(method,token,*(round(result[k][0]*100/result["valid"],3) for k in ("depth","normal")),flush=True)
    return result


def pack(name,check=False):
    require_front(name)
    spec,pins,evidence = bundle(name)
    photo = read_front(spec)
    cache = Cache(HOME,False)
    bank = Cache(BANK,False)
    frame = dict(frames_for(cache,[photo],HEIGHT)[0],used=True)
    native = read_build(BANK,evidence["view"])["frames"]["Front"]
    if native["job"]!=spec["job"] or native["source"]!=pins["image.png"] or native["maps"]!=pins["fields.npz"]:
        raise ValueError("Different capture in viewer")
    archive = evidence["view"]
    methods = {m:build(cache,photo,frame,pins,evidence,m,archive) for m in DEFAULTS}
    choice = "joint"
    report = dict(schema=1,subject="orla",studies=dict(orbitSelected=archive),
                  front=dict(archive=archive,job=spec["job"],order=list(methods),choice=choice,methods=methods))
    ident = Path(bank.blob(encode(report),"json")).stem
    pin = dict(schema=1,report=ident,run=choice,archive=archive)
    if check and pin!=read(HERE/(name+"-shell.json")):
        raise ValueError("Changed front replay")
    if check:
        for method,item in methods.items():
            row,model,_ = restore(item)
            z = np.load(HOME/"work"/row["solver"]/"field.npy",allow_pickle=False)
            topology,chart = verify_geometry(photo.view,model,z)
            if topology!=row["stats"]["topology"] or chart!=row["diagnostic"]["chart"]:
                raise ValueError("Changed surface or projection")
    atomic(DEST/(name+"-shell.json"),encode(pin))
    print("http://127.0.0.1:5204/sculpt/?walk="+ident+"&run="+choice)


def require_front(name):
    """Keep the diagnostic edge experiment out of all hollow fits."""
    from h3_framed_review import EXPOSURES, pin
    if name not in ("feather","studio") or name not in EXPOSURES:
        raise ValueError("A covered hairless front with verified open eyes is required for a fit")
    record = read(pin(name))
    if (record["photo"]!=EXPOSURES[name][0] or record["metrics"].get("eyesOpen") is not True
            or record["metrics"].get("approximate") is not False):
        raise ValueError("Only measured eye locations are eligible")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--take",choices=read(HERE/"cover-evidence.json"),required=True)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    pack(args.take,args.check)
