"""Numerical readings of the existing slope and difference layers on a marked pixel."""
import argparse
from base64 import b64encode
from pathlib import Path
import zlib

import cv2
import numpy as np

import h3_photo_maps as photo
from h3_photo_maps import OUT, HERE, read, sha, mosaic
from h3_photo_release import bank, PIN, STAGES, TILE, slopes, camera

PROBE = "photo-inspector.json"


def pack(vec,deg,ok,mask):
    """Little-endian uint16 XYZ and hundredths of a degree. Missing slopes have an explicit sentinel."""
    if (vec.shape!=(int(mask.sum()),3) or deg.shape!=ok.shape or ok.shape!=vec.shape[:1] or
            mask.dtype!=bool or ok.dtype!=bool or not np.isfinite(vec[ok]).all() or
            not np.isfinite(deg[ok]).all() or np.any((deg[ok]<0)|(deg[ok]>180)) or
            np.any(abs(np.linalg.norm(vec[ok],axis=1)-1.)>2.e-6)):
        raise ValueError("Check derivative readings")
    pixels = np.zeros((*mask.shape,4),"<u2")
    records = np.zeros((len(vec),4),"<u2")
    records[ok,:3] = np.rint(vec[ok].astype(float)*32767.+32768.).astype("uint16")
    records[ok,3] = np.rint(deg[ok].astype(float)*100.).astype("uint16")
    records[~ok,3] = 65535
    pixels[mask] = records
    raw = pixels.tobytes()
    code = zlib.compress(raw,3)
    if zlib.decompress(code)!=raw:
        raise ValueError("Corrupt numerical record")
    return dict(width=mask.shape[1],height=mask.shape[0],bytes=b64encode(code).decode("ascii"))


def build(proof):
    cache = bank.Cache(bank.BANK,False)
    root = bank.BANK/"review"
    lens = camera()
    index,counts = {},{}
    masks = {"body":photo.source(),"balanced":photo.traced(),"traced":photo.checked_outline()}
    for key,(_,nroot,zroot,_) in STAGES.items():
        digest = proof["keys"][key]
        path = root/(digest+".json")
        if sha(path)!=digest:
            raise ValueError("Different image set")
        data = read(path)
        fields = {}
        for file,name in ((nroot,"normal"),(zroot,"depth")):
            src = OUT/file/(name+".npy")
            if sha(src)!=data["stats"][name]["field"]:
                raise ValueError("Check stage "+key)
            fields[name] = np.load(src,mmap_mode="r")
        mask = masks[nroot]
        tiles = {}
        bins = np.zeros(5,int)
        for b in range(0,len(mask),TILE):
            for a in range(0,mask.shape[1],TILE):
                window = mask[b:b+TILE,a:a+TILE]
                if not window.any():
                    continue
                y,x = np.nonzero(window)
                y,x = y+b,x+a
                v,ok = slopes.directions(fields["depth"],mask,x,y,lens)
                angle = mosaic.angles(fields["normal"][y,x],v)
                cats = np.searchsorted([5.,10.,25.],angle)
                cats[~ok] = 4
                bins += np.bincount(cats,minlength=len(bins))
                tile = pack(v,angle,ok,window)
                tiles[f"{a//TILE},{b//TILE}"] = cache.blob(bank.encode(tile),"json")
        d = data["geometryStudy"]["delivery"]
        if (d["angleCounts"]!=bins.tolist() or set(d["pixels"]["tiles"])!=set(tiles) or
                d["pixels"]["step"]!=TILE):
            raise ValueError("The diagnostic colours and numbers disagree")
        index[digest],counts[key] = tiles,bins.tolist()
        print(key,counts[key],flush=True)
    table = dict(schema=1,menu=proof["menu"],step=TILE,stages=index)
    file = Path(cache.blob(bank.encode(table),"json")).stem
    return dict(schema=1,index=file,menu=proof["menu"],counts=counts)


def check(proof,meta):
    root = bank.BANK/"review"
    file = root/(meta["index"]+".json")
    if meta["menu"]!=proof["menu"] or sha(file)!=meta["index"]:
        raise ValueError("Check slope readout manifest")
    table = read(file)
    if (table["menu"]!=proof["menu"] or set(table["stages"])!=set(proof["keys"].values()) or
            table["schema"]!=1 or table["step"]!=TILE):
        raise ValueError("Wrong front or stage")
    for group in table["stages"].values():
        for f in group.values():
            if Path(f).name!=f or sha(root/f)!=Path(f).stem:
                raise ValueError("Missing or corrupt measurement for a slope")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--rebuild",action="store_true")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    proof = read(HERE/PIN)
    result = build(proof) if args.rebuild or not args.check else read(HERE/PROBE)
    check(proof,result)
    if args.check:
        if result!=read(HERE/PROBE):
            raise ValueError("Check measured directions")
    else:
        photo.write_report(OUT/PROBE,result)
    print(result["index"])
