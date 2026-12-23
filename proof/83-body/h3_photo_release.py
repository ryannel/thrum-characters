"""Publish the paired photo maps, their numerical pixels and compact review stages."""
import argparse
from base64 import b64encode
import os
from pathlib import Path
import shutil
import tempfile
import zlib

import cv2
import numpy as np

import h3_photo_maps as photo
from h3_photo_maps import OUT, HERE, PHOTO, SIZE, batches, sha, read, write_report
from h3_photo_viewer import bank, camera, publish, slope_display, view
from depth.photo_fields import mosaic, slopes

PIN = "photo-front.json"
TILE = 256
# Each item points to the exact normal and depth work directories.
FIRST = {
    "maps":("Composite","balanced","period",
            "The same 28 windows cover the figure for both models. Depth has a four-pixel diagonal correction. Neither model supplies measurements to the other."),
    "body":("Full frame only","body","body",
            "One prediction per model, placed on the photo grid before any close-ups. The earlier outline and nearest-ray extensions remain visible."),
    "joined":("Before depth correction","balanced","balanced",
            "Same normals and same local depths as the composite, before subtracting the measured four-pixel diagonal from depth.")
}

STAGES = {
    "maps":("Composite","traced","adaptive",
            "28 windows from one photo. The silhouette follows the colour image. Repeated depth readings isolate a four-cell pattern. Both maps remain independent."),
    "body":FIRST["body"],
    "joined":("Before corrections","balanced","balanced",
              "Close-ups placed on the original finger trace. No correction yet for the diagonal depth pattern or the clipped foot."),
    "prior":("Before outline check","balanced","period",
             "First detector correction. The foot and leg gap still use the earlier outline."),
    "fixed":("Before local correction","traced","traced",
             "The colour outline is fixed. Depth uses one limit per window for the repeating diagonal. The normals match the composite.")
}


def pack(normal,depth,dominant):
    """Little-endian uint16 RGB, height, then one byte for the leading window."""
    h,w = depth.shape
    if (normal.shape!=(h,w,3) or normal.dtype!=np.uint16 or depth.dtype!=np.uint16 or
            dominant.shape!=(h,w) or dominant.dtype!=np.uint8 or
            np.any((normal!=0)!=(depth!=0)[...,None])):
        raise ValueError("Check normal and depth support before packing")
    buf = np.empty((h,w,9),np.uint8)
    buf[:,:,:6] = normal.astype("<u2",order="C").view(np.uint8)
    buf[:,:,6:8] = depth.astype("<u2",order="C").view(np.uint8).reshape(h,w,2)
    buf[:,:,8] = dominant
    raw = buf.tobytes()
    compressed = zlib.compress(raw,3)
    if zlib.decompress(compressed)!=raw:
        raise ValueError("Damaged numerical preview")
    return dict(width=w,height=h,bytes=b64encode(compressed).decode("ascii"))


def tiles(cache,nroot,zroot,dominant):
    n = cv2.imread(str(nroot/"normal16.png"),cv2.IMREAD_UNCHANGED)[:,:,::-1]
    z = cv2.imread(str(zroot/"depth16.png"),cv2.IMREAD_UNCHANGED)
    if n.shape!=(*SIZE[::-1],3) or z.shape!=SIZE[::-1]:
        raise ValueError("Check both output grids")
    out = {}
    for y in range(0,len(n),TILE):
        for x in range(0,n.shape[1],TILE):
            roi = np.s_[y:y+TILE,x:x+TILE]
            if z[roi].any() or n[roi].any():
                key = str(x//TILE)+","+str(y//TILE)
                out[key] = cache.blob(bank.encode(pack(n[roi],z[roi],dominant[roi])),"json")
    return out


def agreement(cache,nroot,zroot,mask):
    """Colour only a diagnostic. Both source fields stay byte-for-byte unchanged."""
    n = np.load(nroot/"normal.npy",mmap_mode="r")
    z = np.load(zroot/"depth.npy",mmap_mode="r")
    out = np.zeros((*mask.shape,3),np.uint8)
    counts = np.zeros(5,int)
    palette = np.asarray([[34,92,91],[76,177,154],[247,190,88],[236,99,86],[194,130,232]],np.uint8)
    cam = camera()
    for x,y in batches(mask):
        vec,ok = slopes.directions(z,mask,x,y,cam)
        category = np.searchsorted([5.,10.,25.],mosaic.angles(n[y,x],vec))
        category[~ok] = 4
        counts += np.bincount(category,minlength=len(counts))
        out[y,x] = palette[category]
    return bank.image(cache,out),counts.tolist()


def leading(root):
    meta = read(OUT/"balanced/normal.json")
    path = OUT/root/"normal-window.png"
    if sha(path)!=read(OUT/root/"normal.json")["dominant"]:
        raise ValueError("Unrecognised contribution order")
    names = {row["index"]:name for name,row in meta["windows"].items()}
    dominant = cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    support = photo.checked_outline() if root=="traced" else photo.traced()
    if not set(np.unique(dominant))<={0,*names} or not np.array_equal(dominant>0,support):
        raise ValueError("Check the window numbers")
    return dominant,names


def render(cache,key,stages,template,outline,normal_layers,origins):
    title,n,z,note = stages[key]
    nroot,zroot = OUT/n,OUT/z
    mask = photo.source() if key=="body" else photo.traced()
    if key=="body":
        dominant,names = np.zeros(mask.shape,np.uint8),{}
    else:
        dominant,names = origins[n]
        if n=="traced":
            mask = photo.checked_outline()
    if n not in normal_layers:
        normal_layers[n] = publish(cache,nroot,mask,n,"normal")
    normals,ns = normal_layers[n]
    depth,zs = publish(cache,zroot,mask,z,"depth")
    if ns["outline"]!=zs["outline"] or ns["visible"]!=zs["visible"]:
        raise ValueError("Mismatched geometry support")
    maps,counts = agreement(cache,nroot,zroot,mask)
    f = template["frames"]["Front"]
    # Preserve the signed source, eye ruler and crop targets of the original.
    images = dict(colour=f["images"]["colour"],normal=normals,depth=depth,
                  slope=slope_display(cache,zroot,mask),agreement=maps,outline=outline)
    files = {s:cache.blob((root/(s+"16.png")).read_bytes(),"png")
             for s,root in (("normal",nroot),("depth",zroot))}
    if files!={"normal":ns["png"]+".png","depth":zs["png"]+".png"}:
        raise ValueError("Invalid 16-bit download")
    print("Index",key,flush=True)
    pixels = dict(step=TILE,windows=names,tiles=tiles(cache,nroot,zroot,dominant))
    desc = (note+" The photo fixes the outline. The depth scale assumes 1.71 m. Camera right, up and toward the eye are positive. "
            "A colour edge can still affect both models. Gaps and occlusions need separate inspection. No sculpt is approved.")
    frame = dict(f,study=dict(f["study"],sampler=title,prompt=desc),maps=ns["field"],images=images,note=note)
    meta = dict(template["geometryStudy"],method=title,
                delivery=dict(id=key,pixels=pixels,downloads=files,angleCounts=counts))
    if stages is not FIRST:
        prior = photo.source()
        meta["delivery"]["changes"] = dict(added=int((mask&~prior).sum()),removed=int((prior&~mask).sum()))
    stats = {s:{k:m[k] for k in ("visible","extended","image","outline","field","png")}
             for s,m in (("normal",ns),("depth",zs))}
    row = dict(template,h3Study=title,geometryStudy=meta,frames=dict(Front=frame),stats=stats,finding=note)
    return Path(cache.blob(bank.encode(row),"json")).stem


def snapshot(manifest,stages):
    """Verified private copies survive overwriting the intermediate arrays on replay."""
    paths = {}
    for signal,k in zip(("normal","depth"),stages["maps"][1:3],strict=True):
        for ext in (".npy","16.png",".json"):
            path = OUT/k/(signal+ext)
            paths[path.name] = path
    paths["outline.png"] = OUT/("support" if stages is FIRST else "perimeter")/"outline.png"
    record = dict(schema=1,photo=PHOTO,grid=list(SIZE),viewer=manifest,
        normal="RGB, right, up, toward camera. Decode (RGB - 32768) / 32767 then normalise.",
        depth="Metres toward camera under a 1.71 m assumption. Decode (value - 32768) * 0.25 / 32767.",
        mask="All zero outside support. Float files store directions or metres directly.",
        files={name:sha(path) for name,path in paths.items()})
    dest = OUT/"front"/manifest["keys"]["maps"][:16]
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            for name,path in paths.items():
                shutil.copyfile(path,Path(tmp)/name)
            write_report(Path(tmp)/"readme.json",record)
            os.replace(tmp,dest)
    if (read(dest/"readme.json")!=record or
            any(sha(dest/name)!=digest for name,digest in record["files"].items())):
        raise ValueError("Check existing immutable data export")
    print("Native files",dest,flush=True)
    return sha(dest/"readme.json")


def build(*,first=False):
    stages = FIRST if first else STAGES
    cache = bank.Cache(bank.BANK,False)
    previous = read(HERE/"photo-composites.json")
    for side,key in (("normal","balanced"),("depth","period"),("normal","body"),("depth","body"),("depth","balanced")):
        if sha(OUT/key/(side+".json"))!=previous[side][key]["log"]:
            raise ValueError("Restore the compared map stages")
    mask = photo.traced()
    base = view(cache,mask,"balanced",("normal",))
    template = read(bank.BANK/"review"/(base+".json"))
    origins = {"balanced":leading("balanced")}
    if not first:
        expected = read(HERE/"photo-perimeter.json")
        if (expected["normal"]!=sha(OUT/"traced/normal.json") or
                any(expected["depth"][z]["record"]!=sha(OUT/z/"depth.json") for z in ("traced","adaptive"))):
            raise ValueError("Check perimeter and local correction files")
        origins["traced"] = leading("traced")
    original = photo.source()
    outlines = {}
    for key in ("balanced",) if first else ("body","balanced","traced"):
        support = {"body":photo.source,"balanced":photo.traced,"traced":photo.checked_outline}[key]()
        change = np.zeros((*support.shape,3),"uint8")
        change[support] = (117,166,161)
        change[original&~support] = (255,85,154)
        change[~original&support] = (255,195,77)
        outlines[key] = bank.image(cache,change)
    normal_layers = {}
    keys = {k:render(cache,k,stages,template,outlines["balanced" if first else n],normal_layers,origins)
            for k,(_,n,_,_) in stages.items()}
    menu = dict(schema=1,source=PHOTO,methods=list(keys.values()))
    index = Path(cache.blob(bank.encode(menu),"json")).stem
    manifest = dict(schema=1,photo=PHOTO,outline=photo.TRACED if first else photo.PERIMETER,menu=index,keys=keys)
    report = dict(manifest,snapshot=snapshot(manifest,stages))
    if not first:
        from h3_photo_contact import audit
        report["finger"] = audit()
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--first",action="store_true",help="Reproduce the archived pre-perimeter viewer")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    if args.first:
        PIN = "photo-front-v1.json"
    result = build(first=args.first)
    if args.check:
        if read(HERE/PIN)!=result:
            raise ValueError("Changed front data or viewer")
    else:
        write_report(OUT/PIN,result)
    print(result["menu"])
