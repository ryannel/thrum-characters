"""Check the colour boundary, prediction and exported sculpt on one saved exposure."""
import argparse
import base64

import cv2
import numpy as np
from PIL import Image

from h3 import SIZE, digest
from h3_capture_front import RAW, read_front
from h3_sample_review import start
import h3_map_contact
from h3_front_sections import (read, read_build, BANK, HOME, HERE, Cache, front, atomic,
                               encode, sealed, Portrait, sensor)
from h3_local import bank
from h3_review_detail import REGIONS
from depth import matte
from raster import raster

PIN="inspection-study.json"
SUMMARY="inspection-checks.json"
# Named review boxes on this one exposure, in native pixels. No coordinate
# from this list reaches a boundary decision, field calibration or fit.
PROBES=dict(face=[2060,300,3590,1400],crown=[2060,300,3590,775],
            earLeft=[2380,775,2515,1120],earRight=[3100,775,3270,1120],
            chin=[2480,1130,3180,1425],floor=[0,7850,5632,8448])


def topology(mask):
    """Report islands on both sides. A closed gap may be a real opening."""
    if mask.dtype!=bool or mask.ndim!=2:
        raise ValueError("Binary outline needed")
    def components(layer,connectivity):
        count,labels,stats,_=cv2.connectedComponentsWithStats(layer.astype('uint8'),connectivity=connectivity)
        sizes=stats[1:,4]
        return dict(count=int(count-1),smallest=int(sizes.min()) if sizes.size else 0,
                    area=int(sizes.sum()))
    return dict(subject=components(mask,8),background=components(~mask,4))


def errors(delta):
    visible=np.isfinite(delta)
    a=delta[visible]
    if not len(a):
        raise ValueError("No crossing on this camera")
    return dict(meanPx=round(float(np.abs(a).mean()),4),p95Px=float(np.percentile(abs(a),95)),
                inward=int((a<-2).sum()),outward=int((a>2).sum()),unclear=int((~visible).sum()))


def contrasts(scan,select):
    """Sensitivity only. An alternate plate could also change the subject and lighting."""
    colour=scan.inside[select]
    plate=scan.outside[select]
    result={}
    for name,value in dict(observed=plate,black=0,dark=24,mid=128,light=245,white=255).items():
        difference=np.linalg.norm(colour-value,axis=1)
        result[name]=np.percentile(difference,[5,50]).round(2).tolist()
    return dict(backdrop=np.median(plate,axis=0).tolist(),distance=result)


def report(scan,regions,masks,check):
    delta={k:scan.errors(mask) for k,mask in masks.items()}
    rows={}
    for name,box in regions.items():
        area=scan.select(box)
        chosen=area&scan.clear
        common=chosen&np.logical_and.reduce([np.isfinite(d) for d in delta.values()])
        x,y,r,b=box
        q=np.s_[y:b,x:r]
        old=check.previous[q]
        new=check.alpha[q]>=128
        rows[name]=dict(box=box,scans=int(area.sum()),clear=int(chosen.sum()),common=int(common.sum()),
                        restored=int((new&~old).sum()),hidden=int((old&~new).sum()),
                        uncertainPx=int(check.uncertain[q].sum()),
                        **contrasts(scan,chosen),
                        errors={k:errors(d[chosen]) for k,d in delta.items()},
                        commonErrors={k:errors(d[common]) for k,d in delta.items()})
    return rows


def transitions(scan,field,box,selection):
    """Distance to strongest normal turn in a fixed band around the RGB jump.

    The direction of a surface can turn well before a silhouette or remain
    constant through it. This diagnostic never supplies a silhouette.
    """
    x,y,r,b=box
    h,w=field.shape[:2]
    pitch=(r-x)/w
    if (field.shape!=(h,w,3) or (b-y)/h!=pitch or not np.isfinite(field).all()):
        raise ValueError("Different normal sensor")
    chosen=selection&scan.clear
    unit=scan.step[chosen]
    origin=scan.centre[chosen]+unit*scan.offset[chosen,None]
    q=(origin+.5-[x,y])/pitch-.5
    k=np.arange(-int(28/pitch),int(28/pitch)+1)
    centres=np.rint(q[:,None,:]+unit[:,None,:]*k[None,:,None]).astype(int)
    valid=np.all((centres>=0)&(centres<[w,h]),axis=(1,2))
    centres,unit,q=centres[valid],unit[valid],q[valid]
    i,j=centres.transpose(2,0,1)
    normals=field[j,i].astype(float)
    normals/=np.maximum(np.linalg.norm(normals,axis=2,keepdims=True),1.e-8)
    turns=np.linalg.norm(np.diff(normals,axis=1),axis=2)
    peak=turns.argmax(axis=1)
    rows=np.arange(len(peak))
    u=centres[rows,peak]+.5*unit
    offset=pitch*np.sum((u-q)*unit,axis=1)
    useful=(turns[rows,peak]>=2*np.sin(np.radians(2.5)))&(peak>0)&(peak<turns.shape[1]-1)
    if not useful.any():
        raise ValueError("No informative normal turn")
    return dict(total=int(chosen.sum()),measured=int(useful.sum()),
                turnPx=np.percentile(offset[useful],[5,50,95]).round(2).tolist(),
                outside=int((offset[useful]>2).sum()))


def field_health(check,normal,depth,box):
    """Count zeros and invalids inside the photo, even outside the scoring mask."""
    x,y,r,b=box
    h,w=depth.shape
    if (normal.shape!=(h,w,3) or (r-x)*h!=(b-y)*w or
            not np.isfinite(normal).all() or not np.isfinite(depth).all()):
        raise ValueError("Missing or misregistered field")
    pixels=check.alpha[y:b,x:r]
    inside=cv2.resize(pixels,(w,h),interpolation=cv2.INTER_AREA)>=128
    bad=(np.linalg.norm(normal,axis=2)<.01)|(depth==0)
    return dict(inside=int(inside.sum()),bad=int((inside&bad).sum()),total=int(inside.size))


def score_layer(item,block,read_tile):
    """Use exactly the inclusion byte behind the viewer's original pixel readout."""
    w,h=item["size"]
    result=np.zeros((h,w),bool)
    for y in range(0,h,block):
        for x in range(0,w,block):
            tile=read_tile(item["tiles"][f"{x//block}-{y//block}"])
            rows,cols=min(block,h-y),min(block,w-x)
            if (tile["x"],tile["y"],tile["h"],tile["w"])!=(x,y,rows,cols):
                raise ValueError("Different native sample tile")
            total=rows*cols
            blob=base64.b64decode(tile["values"],validate=True)
            if len(blob)!=17*total:
                raise ValueError("Truncated native values")
            group=np.frombuffer(blob,'uint8',offset=16*total)
            if (group>7).any():
                raise ValueError("Unknown observation class")
            result[y:y+rows,x:x+cols]=group.reshape(rows,cols)==0
    if int(result.sum())!=item["counts"]["Included"]:
        raise ValueError("Changed the original sample count")
    return result


def compare_previews(cache,maps,check,crops):
    """A real mask only subtracts. Count both directions of the old switch."""
    stats={}
    for name,item in maps["items"].items():
        if name=="torso":
            continue
        def tile(token):
            return read_build(HOME,token)
        use=score_layer(item,maps["block"],tile)
        x,y,r,b=item["box"]
        alpha=check.alpha[y:b,x:r]
        w,h=item["size"]
        pixels=cv2.resize(alpha,(w,h),interpolation=cv2.INTER_AREA)
        inside=pixels>=128
        # The photograph clips once on the display. This second mask is
        # strictly on the native prediction grid, with no interpolation or fill.
        item["scoreMask"]=bank.image(cache,use.astype("uint8")*255)
        stats[name]=dict(photo=int(inside.sum()),scored=int(use.sum()),both=int((use&inside).sum()),
                         lost=int((inside&~use).sum()),outside=int((use&~inside).sum()))
        if name not in crops:
            continue
        def load(token):
            path=BANK/"review"/token
            if digest(path)+".png"!=token:
                raise ValueError("Wrong normal map")
            return cv2.imread(str(path),cv2.IMREAD_COLOR)
        a,b=load(crops[name]["raw"]),load(item["normal"])
        legacy=(a!=18).any(axis=2)
        if a.shape!=b.shape or not np.array_equal(a[legacy],b[legacy]):
            raise ValueError("Earlier preview changed a normal inside the mask")
        stats[name]["earlier"]=dict(lit=int(legacy.sum()),extra=int((legacy&~inside).sum()),
                                    lost=int((inside&~legacy).sum()),outside=int((legacy&(pixels==0)).sum()))
    return stats


def inspect_fields(folder,maps,check,scan,regions):
    health,turns={},{}
    def field(name,suffix,data):
        n=data["normal"+suffix]
        z=data["pointmap"+suffix][...,2]
        item=maps["items"][name]
        if list(z.shape[::-1])!=item["size"]:
            raise ValueError("Different saved map size")
        box=item["box"]
        health[name]=field_health(check,n,z,box)
        if name in REGIONS:
            targets=("face","crown","earLeft","earRight") if name=="head" else (name,)
            for key in targets:
                turns[key]=transitions(scan,n,box,scan.select(regions[key]))
    with np.load(folder/"fields.npz",allow_pickle=False) as data:
        field("frame","",data)
        field("torso","_crop",data)
    with np.load(folder/"samples/samples.npz",allow_pickle=False) as data:
        for name,(suffix,_) in REGIONS.items():
            field(name,suffix,data)
    return health,turns


def contour(mask):
    """Trace exact native pixel edges. Compress runs without simplifying bends."""
    if mask[:,[0,-1]].any() or mask[[0,-1]].any():
        raise ValueError("Clipped native contour")
    def segments(a):
        edge=a[1:]!=a[:-1]
        y,x=np.nonzero(edge[:,1:]!=edge[:,:-1])
        if not len(x) or len(x)%2 or not np.array_equal(y[::2],y[1::2]):
            raise ValueError("Open pixel contour")
        return np.column_stack((x[::2]+1,y[::2]+1,x[1::2]+1,y[1::2]+1))
    return np.vstack((segments(mask),segments(mask.T)[:,[1,0,3,2]])).ravel().tolist()


def verify(rows,shape,health):
    for side in ("subject","background"):
        if (shape["contact"][side]["count"]!=shape["photo"][side]["count"]):
            raise ValueError("Photo outline changed connected regions")
    for key,row in rows.items():
        if row["clear"]*2<row["scans"] or row["common"]*2<row["clear"]:
            raise ValueError("Too few consistent edge crossings in "+key)
        if row["commonErrors"]["photo"]["meanPx"]>row["commonErrors"]["previous"]["meanPx"]:
            raise ValueError("Outline regressed on "+key)
    for key,entry in health.items():
        if not entry["inside"] or entry["bad"]:
            raise ValueError("Missing raw samples in "+key)


def build():
    pin=read(HERE/"source-study.json")
    book=read_build(BANK,pin["report"])
    study=book["front"]
    maps=study["nativeMaps"]
    solver,pins,_,token,plan=start("feather")
    spec=solver.spec
    folder=RAW/spec["job"]
    if (maps["photo"]!=pins["image.png"] or pin["source"]!=maps["photo"] or
            pin["samples"]!=maps["samples"] or token!=pin["samples"] or study["sensors"]["size"]!=list(SIZE)):
        raise ValueError("Different front measurements")
    # Read the saved GLB in the same camera. Do not feed any hits into the outline.
    row,mesh,_=front.restore(study["methods"][study["choice"]])
    if row["glb"]!=pin["methods"][study["choice"]]["mesh"]:
        raise ValueError("Different sculpt")
    photo=read_front(spec)
    view=sensor(photo.view,Portrait(**study["optics"]["camera"]))
    previous=row["frames"][0]["images"]["mask"]
    cache=Cache(HOME,False)
    path=HOME/"review"/previous
    if digest(path)+".png"!=previous:
        raise ValueError("Changed the historical photo outline")
    with Image.open(path) as old:
        if not np.array_equal(np.asarray(old),view.foreground.astype('uint8')*255):
            raise ValueError("Different colour outline in the viewer")
    with Image.open(folder/"image.png") as im:
        rgb=np.asarray(im.convert("RGB"))
    check=matte.trace(rgb,view.foreground)
    check,base,contact=h3_map_contact.apply(rgb,photo,solver,plan,check,read(HERE/"contact-marks.json"),contour)
    scan=matte.scans(rgb,check.previous)
    cam=view.camera.resample(SIZE[0]/view.z.shape[1])
    visible=raster(cam.project(mesh.xyz),mesh.faces,*SIZE)[0]>=0
    masks=dict(previous=check.previous,photo=check.alpha>=128,sculpt=visible)
    boxes={k:item["box"] for k,item in maps["items"].items()}
    boxes.update(PROBES)
    rows=report(scan,boxes,masks,check)
    shape={k:topology(mask) for k,mask in masks.items()}
    shape["contact"]=topology(base)
    health,turns=inspect_fields(folder,maps,check,scan,boxes)
    comparisons=compare_previews(cache,maps,check,study["pairs"]["fans"][study["choice"]]["crops"])
    verify(rows,shape,health)
    values=dict(schema=1,photo=maps["photo"],fields=pins["fields.npz"],samples=pin["samples"],
                mesh=row["glb"],previous=previous,previews=comparisons,contact=contact,topology=shape,regions=rows,health=health,turns=turns)
    maps["outline"]=bank.image(cache,check.alpha)
    # Reveal only the immediate neighbourhood for inspection. Full raw
    # predictions remain available independently in Read maps.
    band=cv2.dilate(masks["photo"].astype("uint8"),np.ones((57,57),"uint8"))
    maps["inspection"]=dict(mesh=row["glb"],margin=bank.image(cache,band*255),
            paths=sealed(cache,{k:contour(mask) for k,mask in masks.items()}),
            previous=previous,previews=comparisons,contact=contact,regions=rows,turns=turns,health=health)
    return dict(pin,report=sealed(Cache(BANK,False),book)),values


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    pin,stats=build()
    for name,value in ((PIN,pin),(SUMMARY,stats)):
        if args.check:
            if read(HERE/name)!=value:
                raise ValueError("Changed inspection record in "+name)
        else:
            atomic(front.DEST/name,encode(value))
    print("http://127.0.0.1:5204/sculpt/?walk="+pin["report"]+"&run="+pin["choice"])
    for key in ("face","hand0","hand1","floor"):
        print(key,stats["regions"][key]["errors"])
    print("Review required for unresolved edges and normal turns.",stats["turns"]["crown"])
