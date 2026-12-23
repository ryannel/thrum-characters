"""Verify the frozen Orla pair, or reconstruct it from saved measurements offline."""
import argparse
from base64 import b64decode
from pathlib import Path
import zlib

import cv2
import numpy as np

from h3_photo_maps import OUT, HERE, PHOTO, SIZE, read, sha
from h3_photo_replay import run
from h3_photo_release import bank, PIN


def rebuild(*,archive=False):
    """Each step verifies the preceding input. Only local observations are read."""
    run("replay","--rebuild","--check")
    if archive:
        run("release","--first","--check")
    run("perimeter")
    run("refine")
    run("depth","adaptive")
    run("validation","traced","adaptive","--normal","traced")
    run("accuracy","--check")
    run("contact","--check")
    run("release","--check")
    run("probe","--rebuild","--check")


def file_at(directory,filename,digest):
    path = directory/filename
    if Path(filename).name!=filename or not path.is_file() or sha(path)!=digest:
        raise ValueError(f"Missing or changed {path}")
    return path


def check_pixels(payload,rgb,z):
    """Independently unpack the viewer data as one record per photo pixel."""
    w,h = payload["width"],payload["height"]
    if (h,w)!=z.shape or rgb.shape!=(h,w,3):
        raise ValueError("Wrong tile dimensions")
    raw = zlib.decompress(b64decode(payload["bytes"],validate=True))
    pixels = np.frombuffer(raw,dtype=[("rgb","<u2",(3,)),("z","<u2"),("crop","u1")]).reshape(h,w)
    if not np.array_equal(pixels["rgb"],rgb) or not np.array_equal(pixels["z"],z):
        raise ValueError("Pixel inspector disagrees with a native download")
    if not np.array_equal(pixels["crop"]>0,z!=0):
        raise ValueError("Main crop disagrees with depth coverage")


def check_bundle(proof):
    dest = OUT/"front"/proof["keys"]["maps"][:16]
    data = read(file_at(dest,"readme.json",proof["snapshot"]))
    if (data["photo"]!=PHOTO or tuple(data["grid"])!=SIZE or
            any(data["viewer"][k]!=proof[k] for k in ("photo","outline","menu","keys"))):
        raise ValueError("Wrong photo or build")
    files = {f:file_at(dest,f,d) for f,d in data["files"].items()}
    for name in ("normal","depth"):
        meta = read(files[name+".json"])
        if (meta["image"]!=PHOTO or meta["outline"]!=proof["outline"] or meta["bodyFallback"] or
                meta["extended"] or meta["field"]!=data["files"][name+".npy"] or
                meta["png"]!=data["files"][name+"16.png"]):
            raise ValueError("Check measured support and exported "+name)
    return dest,data


def check_viewer(proof,dest,data):
    root = bank.BANK/"review"
    def cached(f):
        return file_at(root,f,Path(f).stem)
    menu = read(cached(proof["menu"]+".json"))
    if menu["source"]!=PHOTO or set(menu["methods"])!=set(proof["keys"].values()):
        raise ValueError("Check front menu")
    for key,digest in proof["keys"].items():
        row = read(cached(digest+".json"))
        images = row["frames"]["Front"]["images"]
        delivery = row["geometryStudy"]["delivery"]
        if images["colour"]!=PHOTO+".png" or delivery["id"]!=key:
            raise ValueError("Check stage and photo")
        for f in (*images.values(),*delivery["downloads"].values()):
            cached(f)
        if key=="maps":
            for k in ("normal","depth"):
                if delivery["downloads"][k]!=data["files"][k+"16.png"]+".png":
                    raise ValueError("Unexpected download for "+k)
            samples = delivery["pixels"]
    rgb = cv2.imread(str(dest/"normal16.png"),cv2.IMREAD_UNCHANGED)[:,:,::-1]
    z = cv2.imread(str(dest/"depth16.png"),cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(dest/"outline.png"),cv2.IMREAD_UNCHANGED)>0
    if (rgb.dtype!=np.uint16 or z.dtype!=np.uint16 or z.shape!=SIZE[::-1] or rgb.shape!=(*z.shape,3)
            or not np.array_equal(mask,z>0) or not np.array_equal(mask,(rgb>0).all(axis=2))
            or np.any(rgb[~mask])):
        raise ValueError("Mismatched 16-bit maps or outline")
    step = samples["step"]
    seen = set()
    for y in range(0,len(z),step):
        for x in range(0,z.shape[1],step):
            roi = np.s_[y:y+step,x:x+step]
            if mask[roi].any():
                key = str(x//step)+","+str(y//step)
                seen.add(key)
                check_pixels(read(cached(samples["tiles"][key])),rgb[roi],z[roi])
    if seen!=set(samples["tiles"]):
        raise ValueError("Check tile coverage")
    print("Verified",len(seen),"tiles and",int(mask.sum()),"foreground readings")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rebuild",action="store_true",help="Recompute all stages and compare to the saved proof")
    cli.add_argument("--archive",action="store_true",help="Also reproduce the previous menu during rebuild")
    cli.add_argument("--check",action="store_true",help="Check all review images and the composite pixel inspector")
    args = cli.parse_args()
    if args.archive and not args.rebuild:
        cli.error("--archive requires --rebuild")
    if args.rebuild:
        rebuild(archive=args.archive)
    proof = read(HERE/PIN)
    dest,data = check_bundle(proof)
    if args.check or args.rebuild:
        check_viewer(proof,dest,data)
        if not args.rebuild:
            run("probe","--check")
    print("Verified",dest)
    print("http://127.0.0.1:5204/references/?fields="+proof["menu"])


if __name__=="__main__":
    main()
