"""Additional observations of the original pixels. No recapture or composite."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image

from h3 import digest, write, SIZE, HERE
from h3_colour import detail_boxes


def boxes(size,pose):
    known=detail_boxes(size,pose)
    points=pose[:,:2]*size
    def box(points,w):
        w=int(w)
        x,y=np.rint((points.min(0)+points.max(0))/2).astype(int)
        x=int(np.clip(x,w//2,size[0]-w//2))
        y=int(np.clip(y,w*2//3,size[1]-w*2//3))
        return x-w//2,y-w*2//3,x+w//2,y+w*2//3
    return dict(known,_other=box(points[42:63],1152),
                _footA=box(points[[13,15,16,17]],1536),
                _footB=box(points[[14,18,19,20]],1536))


def read(path):
    return json.loads(path.read_bytes())


def plan(root,names,pins):
    if not names or len(set(names))!=len(names):
        raise ValueError("Name each original once")
    jobs={}
    for name in names:
        if name not in pins or Path(name).name!=name:
            raise ValueError("Choose a pinned original")
        folder=root/name
        for file in ("fields.npz","fields.json","image.png"):
            if digest(folder/file)!=pins[name][file]:
                raise ValueError("Changed original "+name)
        base=read(folder/"fields.json")
        with np.load(folder/"fields.npz",allow_pickle=False) as data:
            targets=boxes(SIZE,data["pose"])
        regions={}
        for key,box in targets.items():
            if key in base["regions"]:
                if list(box)!=base["regions"][key]["box"]:
                    raise ValueError("Incompatible framing for "+name)
                continue
            if any(row["box"]==list(box) for row in regions.values()):
                continue
            regions[key]=dict(box=list(box),size=[768,1024],input=[box[2]-box[0],box[3]-box[1]])
        jobs[name]=dict(image=base['image'],fields=base['sha256'],models=base['models'],regions=regions)
    return jobs


def check(folder,job):
    record=read(folder/"tiles.json")
    if (any(record.get(k)!=v for k,v in job.items()) or
            digest(folder/"tiles.npz")!=record["sha256"] or
            set(record["seconds"])!={"normal","pointmap"}):
        raise ValueError("Unbound crop predictions")
    with np.load(folder/"tiles.npz",allow_pickle=False) as data:
        if set(data.files)!={task+k for task in record['seconds'] for k in job['regions']}:
            raise ValueError("Missing or unexpected crop prediction")
        for key in data.files:
            field=data[key]
            if field.shape!=(1024,768,3) or not np.isfinite(field).all():
                raise ValueError("Invalid crop prediction")
    return {f:digest(folder/f) for f in ("tiles.npz","tiles.json")}


def worker(jobs):
    from h3_fields import fcntl,load,measure,LOCK,SERVER,requests,torch
    lock=open("gpu.lock","a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not torch.cuda.is_available() or not 1<=len(jobs)<=5:
        raise ValueError("Use the designated GPU and named batch")
    values={}
    for name,job in jobs.items():
        folder=HERE/name
        if Path(name).name!=name or (folder/"tiles.json").exists() or (folder/"tiles.npz").exists():
            raise ValueError("Refusing to overwrite "+name)
        if digest(folder/"image.png")!=job["image"] or job["models"]!=digest(LOCK):
            raise ValueError("Wrong remote photo or model settings")
        values[name]={}
        job["seconds"]={}
    requests.post(SERVER+"/free",json={"unload_models": True,"free_memory": True},timeout=15).raise_for_status()
    torch.manual_seed(12345)
    for task in ("normal","pointmap"):
        processor,model=load(task)
        for name,job in jobs.items():
            start=time.monotonic()
            folder=HERE/name
            with Image.open(folder/"image.png") as original:
                if original.size!=tuple(SIZE):
                    raise ValueError(name)
                for key,region in job["regions"].items():
                    tile=original.crop(tuple(region["box"]))
                    if tile.size!=tuple(region["input"]):
                        raise ValueError("Changed tile")
                    values[name][task+key]=measure(processor,model,task,tile,(1024,768))
            job["seconds"][task]=round(time.monotonic()-start,3)
            print(name,task,job["seconds"][task],flush=True)
            if task=="pointmap":
                path=folder/"tiles.npz"
                np.savez_compressed(path,**values.pop(name))
                write(folder/"tiles.json",dict(job,sha256=digest(path)))
        del model
        torch.cuda.empty_cache()
    print("FINISHED",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names",nargs="*")
    tasks=cli.add_mutually_exclusive_group(required=True)
    tasks.add_argument("--plan",action="store_true")
    tasks.add_argument("--record",action="store_true")
    tasks.add_argument("--check",action="store_true")
    tasks.add_argument("--worker",type=Path)
    args=cli.parse_args()
    if args.worker:
        worker(read(args.worker))
    else:
        root=HERE.parents[1]/".cache/body83/turn"
        targets=HERE/"h3-sensors.json"
        saved=read(targets) if targets.exists() else {}
        pins=read(HERE/"h3-turns.json")["files"]
        jobs=plan(root,args.names or list(saved),pins)
        count=sum(len(j["regions"]) for j in jobs.values())
        print(len(jobs),"photographs ·",count,"native windows ·",2*count,"predictions ·",
              8*count+32,"forecast seconds · 0 retries · 0 new photographs")
        for name,job in jobs.items():
            print(name,*job["regions"])
            if args.plan:
                continue
            entry=check(root/name,job)
            if entry!=saved.get(name,entry if args.record else None):
                raise ValueError("Changed or unpinned supplementary map for "+name)
            saved[name]=entry
        if args.record:
            write(targets,saved)
