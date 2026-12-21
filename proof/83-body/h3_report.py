"""Readable, non-image measurements from the pinned private Orla reports."""
import argparse
import json
import statistics
import zipfile

from h3_publish import bank, INDEX, ROOT, h3
from h3_surfaces import HOME, record

OUTPUT=INDEX.with_name("h3-evidence.json")
HOURLY=.615  # A40 in CA-MTL-1, including 180 GB of ephemeral disk


def read_frame(job,pins):
    def checked(filename):
        p=ROOT/job/filename
        if h3.digest(p)!=pins[job][filename]:
            raise ValueError(f"Pin or restore {job}/{filename}")
        return bank.read(p)
    image=checked("receipt.json")
    if image["sha256"]!=pins[job]["image.png"] or image["variant"]!=job:
        raise ValueError("Capture input changed")
    if "fields.json" not in pins[job]:
        return dict(image=image["seconds"],models=None)
    fields=checked("fields.json")
    if image["sha256"]!=fields["image"] or fields["sha256"]!=pins[job]["fields.npz"]:
        raise ValueError("Prediction input changed")
    return dict(image=image["seconds"],models=round(sum(fields["seconds"].values()),3))


def camera_flags(camera):
    a,b=camera["target"]
    misses=[]
    if abs((camera["yaw"]-a+180)%360-180)>8:
        misses.append("yaw")
    if abs(camera["pitch"]-b)>8:
        misses.append("pitch")
    if camera["residual"]>.025 or camera["wristSensitivity"]>8:
        misses.append("pose")
    return misses


def samples(row):
    def summary(field,band):
        values=[f["sample"].get(field,{}).get("fixed",{}).get(band) for f in row["frames"].values()]
        values=[v for v in values if v is not None]
        return dict(n=len(values),median=round(statistics.median(values),5) if values else None)
    return dict(sites=row["views"],missing=row["missing"],fine=summary("projected","fine"),
                samePixelsThroughMesh=summary("returned","fine"),downsampled=summary("reduced","fine"),
                onePixelOffset=summary("shifted","fine"),
                readings={k:dict(pair=f["sample"]["views"],held=not f["sample"]["used"][1],
                                 fine=f["sample"]["projected"]["fixed"]["fine"],
                                 aligned=f["sample"]["projected"]["aligned"]["fine"])
                          for k,f in row["frames"].items()})


def report(book):
    ids=book["published"]
    def read(name):
        item=record(bank.REVIEW,ids[name])
        if item["role"]!="h3-"+name:
            raise ValueError("Check pinned report "+name)
        return item
    final=read("final")
    rear=read("singleFields" if "singleFields" in ids else "rearFields")
    rear_photos=read("singleRear") if "singleRear" in ids else rear
    colour=read("rearAudit")
    if colour["sourceReport"]!=ids["singleRear"] or colour["views"]!=rear_photos["views"]:
        raise ValueError("Rear texture screen used different photographs")
    profiles=read("profiles")
    sources=read("sources")
    production=book["groups"]["final"]["jobs"]
    controlled=set(book["groups"]["rearFields"]["jobs"])
    controlled.update(f["job"] for f in rear_photos["frames"].values())
    controlled.update(book["groups"]["highTest"]["jobs"])
    controlled.update(book["groups"]["elevation"]["jobs"])
    jobs=sorted(controlled|set(production))
    costs={job:read_frame(job,book["files"]) for job in jobs}
    def total(names):
        timing={stage:round(sum(costs[job][stage] or 0 for job in names),2) for stage in ("image","models")}
        return dict(captures=len(names),mapped=sum(costs[j]["models"] is not None for j in names),
                    seconds=timing,workerUSD=round(sum(timing.values())*HOURLY/3600,4))
    surfaces={}
    for name in ("pilot","final"):
        raw=read("review_"+name)
        archive=ROOT/(name+".zip")
        if h3.digest(archive)!=book["exports"][name]["archive"]:
            raise ValueError("Unexpected surface archive")
        with zipfile.ZipFile(archive) as z:
            data=z.read("run.json")
        if data!=(HOME/(name+".jsonl")).read_bytes():
            raise ValueError("Reload the reviewed surface run")
        build=json.loads(data)
        if any(f["result"]["builds"]!=build["builds"] for f in raw["frames"].values()):
            raise ValueError("Review and solver disagree about build")
        held=[k for k in raw["views"] if not raw["frames"][k]["result"]["used"]]
        if set(held)!=set(book["fits"][name]["withheld"]):
            raise ValueError("Review and solver disagree about unused views")
        stages={}
        for stage,values in build["evidence"].items():
            overlap={k:values["views"][k]["overlap"] for k in held}
            stages[stage]=dict(held=overlap,meanHeld=round(statistics.mean(overlap.values()),5),
                               components=values["components"],unsupported=values["unsupported"])
        surfaces[name]=dict(seconds=build["seconds"],builds=build["builds"],stages=stages,
            poseDiagnostic={k:raw["frames"][k]["result"]["diagnostic"] for k in held},
            profiles={k:raw["frames"][k]["result"]["profile"] for k in ("Left","Right")})

    return dict(scope="Diagnostic only. Camera fits use predicted joints. Held camera masks did not fit the mesh.",
        costs=dict(directTen=total(production),includingComparisons=total(jobs),
                   basis="Observed image and model seconds at $0.615/h. Excludes startup, idle, downloads, fit and earlier exploration.",
                   jobs=costs),
        cameras={k:dict(job=f["job"],estimated=f["camera"],check=camera_flags(f["camera"]),
                        edges=f.get("edge",[])) for k,f in final["frames"].items()},
        rear={k:dict(shape=f["posterior"],edges=rear["frames"].get(k,{}).get("edge"),
                     texture=colour["frames"][k]["rearRead"])
              for k,f in rear_photos["frames"].items()},
        profiles={k:f["profile"] for k,f in profiles["frames"].items() if "profile" in f},
        surfaces=surfaces,eligible=sources["sourceArea"],lastCandidate=sources["uniqueArea"],
        texture={name:samples(read(name)) for name in ("native","oppositeSkin")},
        ids={k:ids[k] for k in ("final","rearFields","singleRear","singleFields","rearAudit","sources","review_pilot",
                              "review_final","native","oppositeSkin") if k in ids})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="Pin the measured summary after reviewing the study")
    args=parser.parse_args()
    result=report(bank.read(INDEX))
    text=json.dumps(result,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n"
    if args.write:
        OUTPUT.write_text(text)
    if OUTPUT.read_text()!=text:
        raise ValueError("The study no longer matches the recorded measurements")
    print("Verified",len(result["cameras"]),"cameras and",len(result["surfaces"]),"reloaded surface studies")


if __name__=="__main__":
    main()
