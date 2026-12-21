"""Link registered reference pixels to the reloaded, pinned Phase 1 GLBs."""
import argparse
import re
import subprocess as sp

import numpy as np

from h3 import digest, write, HERE
from h3_publish import bank, INDEX, ROOT
from h3_metrics import byte
from h3_archive import restore
from sculpt.surface import Surface
from depth.camera import Camera
from raster import raster, interp

HOME=ROOT.parents[1]/"sculpt81"


def record(review,name):
    if not re.fullmatch(r"[a-f0-9]{64}",name):
        raise ValueError("Invalid address")
    path=review/(name+".json")
    if digest(path)!=name:
        raise ValueError("Missing or altered record")
    return bank.read(path)


def project(cache,mesh,support,f,span,*,side=None):
    cam=Camera(**f["camera"])
    h,w=f["shape"]
    tri,bary,z=raster(cam.project(mesh.xyz),mesh.faces,w,h)
    visible=tri>=0
    measured=None
    if side is not None:
        from h3_profile import projection
        measured=projection(visible[:,::-1] if f["name"]=="Right" else visible,side)
    gray=byte(.5+z/span*.875)
    n=interp(mesh.axes(),mesh.faces,tri,bary)@cam.R.T
    normal=byte(n*.5/np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-8)+.5)
    counts=interp(support[:,None].astype(float),mesh.faces,tri,bary)[:,:,0]
    colour=np.choose(np.minimum(2,np.rint(counts).astype(int))[:,:,None],
                     [np.array([255,165,51]),np.array([93,161,240]),np.array([53,214,177])])
    rgb=colour.astype("uint8")
    for item in (normal,gray,rgb):
        item[~visible]=18
    return (bank.image(cache,normal),bank.image(cache,gray),bank.image(cache,rgb),measured)


def joint_camera(f,shape,body_height=1.71):
    """Map the independent joint fit into the same pixel grid as the export."""
    from sculpt.evidence import orbit
    c=f["camera"]
    x,y,w,h=f["box"]
    a,b=c["offset"]
    scale=shape[1]/f["size"][0]
    if not np.isclose(scale,shape[0]/f["size"][1]):
        raise ValueError("Non-uniform resampling")
    cam=Camera(orbit(c["yaw"],c["pitch"]),c["scale"]*h/body_height,
               [x+w/2+a*h,y+h/2+b*h,0])
    return cam.resample(scale)


def compare_pose(cache,mesh,f,frame,folder):
    """A diagnostic only. Held masks never choose a target or modify the mesh."""
    from sculpt.evidence import iou
    import cv2
    path=folder/frame["images"]["mask"]
    if digest(path)!=path.stem:
        raise ValueError("Wrong validation mask")
    target=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)>0
    dims=target.shape
    if list(dims)!=frame["shape"] or frame["used"]:
        raise ValueError("Expected unmodified withheld camera")
    trials={"requested":Camera(**frame["camera"]),"joints":joint_camera(f,dims)}
    for label,cam in trials.items():
        tri,_,_=raster(cam.project(mesh.xyz),mesh.faces,dims[1],dims[0])
        mask=tri>=0
        out=np.full((*dims,3),18,dtype="uint8")
        out[target & ~mask]=[66,151,255]
        out[target & mask]=[70,150,137]
        out[~target & mask]=[255,160,52]
        f["images"][label+"Error"]=bank.image(cache,out)
        f["result"].setdefault("diagnostic",{})[label]=round(float(iou(mask,target)),4)


def replay(name,book,*,pin=False,restore_zip=False):
    archive=ROOT/(name+".zip")
    config=book["fits"][name]
    if pin:
        source=bank.read(bank.REVIEW/"catalog.json")["orla"]["h3-"+config["group"]]["key"]
        entry=dict(archive=digest(archive),display=source)
        if book.setdefault("exports",{}).setdefault(name,entry)!=entry:
            raise ValueError("Do not replace an earlier surface review")
    entry=book["exports"][name]
    if digest(archive)!=entry["archive"]:
        raise ValueError("Restore exact cached surface archive "+str(archive))
    # No generation, no network and no re-fitting to recreate an old link.
    builds=restore(name,archive,book,HOME)
    if restore_zip:
        sp.run(["node",HERE.parent/"81-sculpt/validate.mjs",HOME/(name+".jsonl"),HOME],check=True)
    data=record(bank.REVIEW,entry["display"])
    if data["role"]!="h3-"+config["group"]:
        raise ValueError("Mismatched reference role")
    report=bank.read(HOME/(name+".jsonl"))
    review=HOME/"review"
    jobs=book["groups"][config["group"]]["jobs"]
    if [data["frames"][v]["job"] for v in data["views"]]!=jobs:
        raise ValueError("Different camera selection")
    cache=bank.Cache(bank.BANK,False)
    stages=[k for k in ("raw","guard","broad","volume") if k in builds]
    versions={k:record(review,builds[k]) for k in stages}
    geometry={}
    for k,row in versions.items():
        path=review/row["glb"]
        if (digest(path)!=path.stem or row["registration"]!=versions["raw"]["registration"]
                or row["calibration"]!=versions["raw"]["calibration"] or row["frames"]!=versions["raw"]["frames"]):
            raise ValueError("Non-matched surfaces")
        geometry[k]=Surface.reload(path)
    for i,angle in enumerate(data["views"]):
        f=data["frames"][angle]
        registration=versions["raw"]["frames"][i]
        if (registration["name"]!=angle or registration["job"]!=f["job"] or
                f["source"]!=book["files"][jobs[i]]["image.png"] or f["maps"]!=book["files"][jobs[i]]["fields.npz"]):
            raise ValueError("Different pixels for the selected camera")
        f["result"]=dict(stage=stages[-1],registration=versions["raw"]["registration"],index=i,
                         used=registration["used"],angle=registration.get("search",{}).get("angle",registration["angle"]),
                         inputs=entry["display"],builds=builds,
                         metrics={k:report["evidence"][k]["views"][angle] for k in stages})
        side=None
        if config.get("profile") and angle in {"Left","Right"}:
            import cv2
            from h3_profile import projection
            path=review/registration["images"]["mask"]
            if digest(path)!=path.stem:
                raise ValueError("Wrong profile mask")
            side=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)>0
            if angle=="Right":
                side=side[:,::-1]
            f["result"]["profile"]={"reference":projection(side,side)}
        for k in stages:
            normal,z,support,measured=project(cache,*geometry[k],registration,versions[k]["span"],side=side)
            if side is not None:
                f["result"]["profile"][k]=measured
            f["images"].update({k+"Normal":normal,k+"Depth":z})
            if k==stages[-1]:
                f["images"]["surfaceSupport"]=support
                if not registration["used"] and "offset" in f.get("camera",{}):
                    compare_pose(cache,geometry[k][0],f,registration,review)
    code="review_"+name
    data.update(role="h3-"+code,h3Study="Orla · "+config.get("title",name)+" · surfaces",
                finding="Registered views of reloaded GLBs. Smooth normals and shared depth scale. Foreground support is an estimate.")
    key=cache.blob(bank.encode(data),"json").split(".")[0]
    with bank.updating(bank.REVIEW/"catalog.json") as catalog:
        catalog["orla"][data["role"]]=dict(key=key,title="H3 · "+data["h3Study"],kind="body",views=data["views"])
    print(code,key)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names",nargs="*")
    cli.add_argument("--pin",action="store_true")
    cli.add_argument("--validate",action="store_true")
    args=cli.parse_args()
    book=bank.read(INDEX)
    for name in args.names or list(book.get("exports",{})):
        replay(name,book,pin=args.pin,restore_zip=args.validate)
    if args.pin:
        write(INDEX,book)
