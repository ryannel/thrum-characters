"""Native skin witnesses from fixed cameras. Requires exact private originals and the reloaded guide."""
import argparse
import numpy as np
import cv2
from PIL import Image

from h3_publish import bank, h3, ROOT, NAMES, checked, INDEX
from h3_metrics import masks
from h3_block import VIEWS
from form_review import orbit, Surface
from body_samples import differences, store, witness, match, Camera, face_geometry, raster, sample, SIDE, PAD
from scipy.ndimage import distance_transform_edt

FRONT = {
    "Forehead": (0.,.057),
    "Cheek": (.025,.095),
    "Clavicle": (.036,.194),
    "Upper arm": (.122,.268),
    "Forearm": (.17,.420),
    "Waist": (.036,.382),
    "Thigh": (.055,.633),
    "Shin": (.055,.815),
}
REAR = {"Upper back":(.038,.222), "Lower back":(.035,.38),
        "Elbow":(.15,.359), "Rear thigh":(.061,.624), "Calf":(.055,.81)}


def view(job, pins, m):
    rec=checked(job,pins[job])
    spec=rec["study"]
    if spec.get("source")!="form":
        raise ValueError("This capture was not conditioned on the mannequin")
    with Image.open(ROOT/job/"image.png") as original:
        rgb=np.asarray(original.convert("RGB"))
        low=original.resize((1024,1536),Image.Resampling.LANCZOS)
    with Image.open(ROOT/job/"guide.png") as image:
        guide=np.asarray(image.convert("RGB"))
    body,blue=masks(low)
    clear=(guide.mean(axis=2)<230)&(guide[:,:,0]==guide[:,:,2])&body&~blue
    use=distance_transform_edt(clear)>5
    h,w=rgb.shape[:2]
    region=cv2.resize(use.astype("uint8"),(w,h),interpolation=cv2.INTER_NEAREST)>0
    region&=rgb[:,:,0].astype(int)>rgb[:,:,2].astype(int)+12
    camera=Camera(orbit(*VIEWS[spec["view"]]),.91*1536/1.71,[512,768,0])
    factor=np.array([w/1024,h/1536])
    if factor[0]!=factor[1]:
        raise ValueError("Unexpected aspect ratio")
    pos=camera.resample(factor[0]).project(m.xyz)
    tri,_,z=raster(pos,m.faces,w,h)
    return dict(angle=NAMES[spec["view"]], job=job, rgb=rgb, use=region, camera=camera,
                factor=factor, tri=tri, z=z, sha=rec["sha256"])


def round_trip(a,b,normals,grid):
    """Send the first frame through the target camera and back with perfect pose."""
    origin=np.floor(grid.min(axis=(0,1))).astype(int)-3
    hi=np.ceil(grid.max(axis=(0,1))).astype(int)+4
    if np.any(origin<0) or np.any(hi>b["use"].shape[::-1]):
        return None
    y,x=np.mgrid[origin[1]:hi[1],origin[0]:hi[0]]
    uv,valid=match(b,a,normals,x,y)
    inverse=sample(a["rgb"],uv,cv2.INTER_CUBIC)
    # A cubic sample must be completely surrounded by eligible target rays.
    safe=cv2.erode(valid.astype("uint8"),np.ones((5,5),"uint8"))
    if not sample(safe,grid-origin,cv2.INTER_NEAREST)[PAD-9:9-PAD,PAD-9:9-PAD].all():
        return None
    return sample(inverse,grid-origin,cv2.INTER_CUBIC).astype("f")


def patches(a,b,m,sites,cache):
    normals,_=face_geometry(m.xyz,m.faces)
    half=cv2.resize(a["rgb"],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    for site,position in sites.items():
        w,largest=witness(a,b,normals,position,1.71)
        if w is None:
            yield site,None,largest
            continue
        x,y=w["xy"]
        r=SIDE//2
        chip=a["rgb"][y-r:y+r,x-r:x+r].astype("f")
        projected=sample(b["rgb"],w["grid"],cv2.INTER_CUBIC).astype("f")
        gy,gx=np.mgrid[y-r:y+r,x-r:x+r]
        reduced=sample(half,(np.stack([gx,gy],-1)+.5)*.5-.5,cv2.INTER_CUBIC).astype("f")
        offset=sample(a["rgb"],np.stack([gx+1,gy],-1),cv2.INTER_CUBIC).astype("f")
        # No search on fine frequencies. Show the aligned score as a sensitivity check only.
        info=dict(views=[a["angle"],b["angle"]],jobs=[a["job"],b["job"]],
                  files=[a["sha"],b["sha"]],pixels=[[x,y],np.rint(w["grid"][r,r]).astype(int).tolist()],
                  projected=differences(chip,projected), reduced=differences(chip,reduced),
                  shifted=differences(chip,offset), distance=round(float(np.sqrt(w["squaredDistance"])),1))
        control=round_trip(a,b,normals,w["grid"])
        variants=[("",chip),("oblique",projected),("half",reduced),("offset",offset)]
        if control is not None:
            info["returned"]=differences(chip,control)
            variants.append(("return",control))
        images={}
        for prefix,item in variants:
            for k,blob in store(cache,item).items():
                name=prefix+k.capitalize() if prefix else k
                images[name]=blob
        yield site,dict(size=[64,64],crop=[0,0,64,64],box=[0,0,64,64],
                        thumb=images["colour"],images=images,sample=info,
                        note="64 × 64 native pixels. The second sample follows the same mannequin rays. Registration, light and invented details can all reduce agreement."),largest


def publish(key,entries):
    source=ROOT/"form/reference.glb"
    record=bank.read(h3.HERE/"form-summary.json")["form"]
    if h3.digest(source)!=record["mesh"]:
        raise ValueError("Wrong block-in")
    m,_=Surface.reload(source)
    m.xyz[:,1]-=.855
    pins=bank.read(INDEX)["files"]
    cache=bank.Cache(bank.BANK,False)
    frames,capacity={},{}
    for start,end in entries:
        a=view(start,pins,m)
        b=view(end,pins,m)
        sites={"Front":FRONT,"Rear":REAR}[a["angle"]]
        if set(sites).intersection(capacity):
            raise ValueError("Duplicate sample sites")
        for site,data,width in patches(a,b,m,sites,cache):
            capacity[site]=width
            if data:
                frames[site]=data
                stats=data["sample"]
                print(site,stats["projected"]["fixed"],stats["reduced"]["fixed"]["fine"],flush=True)
        del a,b
    if not frames:
        raise ValueError("No matching windows")
    role="h3-"+key
    row=dict(name="orla",role=role,kind="detail",h3Study="Material samples",h3Detail=True,
             views=list(frames),frames=frames,stats={},inputs=dict(mesh=record["mesh"]),
             capacity=capacity,finding="Measurements on visible colour only. A matching outline cannot establish matching pores.")
    ident=cache.blob(bank.encode(row),"json").split(".")[0]
    with bank.updating(bank.REVIEW/"catalog.json") as catalog:
        catalog["orla"][role]=dict(title="H3 · Material samples",key=ident,views=list(frames),kind="detail")
    print(key,ident)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key")
    cli.add_argument("--pair",nargs=2,action="append",required=True)
    args=cli.parse_args()
    publish(args.key,args.pair)
