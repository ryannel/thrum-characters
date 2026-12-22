"""Audit H3 wall times from retained graphs and receipts. No inference or API access."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

import h3

HOME = h3.HERE.parents[1] / ".cache/body83"
PIN = h3.HERE / "h3-timing.json"
PAIRS = (("photo16","photo48"),("clean16_rear","clean48_rear"),("active16","active48"))
THREE = ("feather48","flush48","focus48","panel48","studio48")


def read(path):
    return json.loads(path.read_bytes())


def take(folder):
    receipt=read(folder/"receipt.json")
    spec=receipt["study"]
    graph=read(folder/"graph.json")
    cond=graph["MiniMaxH3ImageConditioning.0"]["inputs"]
    width,height=cond.pop("width"),cond.pop("height")
    name=graph["SaveImage.0"]["inputs"].pop("filename_prefix")
    seconds=receipt["seconds"]
    if (name!=folder.name or name!=receipt["variant"] or [width,height]!=spec["size"]
            or spec["size"]!=receipt["size"] or not math.isfinite(seconds) or seconds<=0
            or receipt["graph"]!=h3.digest(folder/"graph.json") or receipt["sha256"]!=h3.digest(folder/"image.png")
            or receipt["modelLock"]!=h3.digest(h3.HERE/"h3-models.json")
            or receipt["extensions"]!=h3.digest(h3.HERE/"h3-turn-models.json")
            or receipt["seed"]!=graph["RandomNoise.0"]["inputs"]["noise_seed"]
            or cond["prompt"]!=spec["prompt"] or set(receipt["inputs"])!=set(spec["guides"])):
        raise ValueError("Check archived H3 input and output for "+name)
    return dict(name=name,seconds=seconds,seed=receipt["seed"],size=[width,height],
                megapixels=round(width*height/1e6,3),targetTokens=width*height//1024,
                guides=len(receipt["inputs"]),sampler=spec["sampler"],
                receipt=h3.digest(folder/"receipt.json")), (graph,receipt["inputs"])


def compare(first,second):
    a,fixed_a=first
    b,fixed_b=second
    if fixed_a!=fixed_b or a["size"]!=[3328,4992] or b["size"]!=[5632,8448]:
        raise ValueError("Only output size and save path may differ")
    return dict(smaller=a,larger=b,ratio=round(b["seconds"]/a["seconds"],4))


def audit():
    pairs=[compare(*(take(HOME/"turn"/k) for k in pair)) for pair in PAIRS]
    runs=[take(HOME/"realism"/k)[0] for k in THREE]
    if not all(r["guides"]==3 and r["size"]==[5632,8448] and r["sampler"]=="lcm" for r in runs):
        raise ValueError("Check the full-size three-reference group")
    return dict(schema=1,matched=pairs,threeInputs=runs,threeMedianSeconds=median(x["seconds"] for x in runs),
                modelGiB=round(sum(x["size"] for x in h3.LOCK["files"].values())/2**30,3))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=audit()
    if args.check and read(PIN)!=evidence:
        raise ValueError("Timings differ from the saved evidence")
    h3.write(HOME/"h3-timing.json",evidence)
    for item in evidence["matched"]:
        print(item["larger"]["sampler"],item["smaller"]["seconds"],item["larger"]["seconds"],item["ratio"])
    print("Three-guide median",evidence["threeMedianSeconds"],"s. Stored model size",evidence["modelGiB"],"GiB")
