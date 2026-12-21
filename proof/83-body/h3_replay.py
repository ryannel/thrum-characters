"""Rebuild private reference comparisons and reload pinned GLBs offline."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time
import zipfile

from h3_publish import bank, INDEX, ROOT, h3

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]


def verify_blob(path,token):
    if not re.fullmatch(r"[a-f0-9]{64}\.(?:json|png|glb)",token):
        raise ValueError("Invalid review address")
    file=path/token
    if not file.is_file() or file.is_symlink() or h3.digest(file)!=file.stem:
        raise ValueError(f"Restore the reviewed artifact {token}")
    return file


def verify_exports(book,names):
    """Include the linked reloaded GLBs and their masks in the read-only check."""
    from h3_archive import required
    home=ROOT.parents[1]/"sculpt81"
    seen=set()
    for name in names:
        entry=book["exports"][name]
        archive=ROOT/(name+".zip")
        if h3.digest(archive)!=entry["archive"]:
            raise ValueError(f"Restore the pinned {name} surface archive")
        with zipfile.ZipFile(archive) as data:
            report=json.loads(data.read("run.json"))
            if report["subject"]!="orla-h3-"+name:
                raise ValueError(f"Unexpected subject for {name}")
            display=bank.read(verify_blob(bank.REVIEW,entry["display"]+".json"))
            if display["role"]!="h3-"+book["fits"][name]["group"]:
                raise ValueError("Surface refers to the wrong comparison")
            for token in required(report,data.read):
                if token not in seen:
                    verify_blob(home/"review",token)
                    seen.add(token)
    if names:
        print(f"Verified {len(names)} surface archives with {len(seen)} unique artifacts")


def verify(pins):
    catalog=bank.read(bank.REVIEW/"catalog.json")["orla"]
    seen=set()
    for code,expected in pins.items():
        name="h3-"+code
        if catalog.get(name,{}).get("key")!=expected:
            raise ValueError(f"Unexpected review id for {name}. Restore the matching inputs and script.")
        report=bank.read(verify_blob(bank.REVIEW,expected+".json"))
        if report["role"]!=name or set(report["views"])!=set(report["frames"]):
            raise ValueError("Different role or camera list")
        for frame in report["frames"].values():
            for asset in [frame.get("thumb"),*frame["images"].values()]:
                if asset and asset not in seen:
                    verify_blob(bank.REVIEW,asset)
                    seen.add(asset)
    print(f"Verified {len(pins)} reports with {len(seen)} unique images")


def direct(book,history):
    groups=["even48","fade48","inset48","compact48","blend48","starter","first3","calibration",
            "profiles","back","beforeRear","afterRear","rearAngles","rearFields","opposite",
            "highTest","lowTest","interimRear","singleRear","singleFields","elevation","pilot","final"]
    groups.extend(g for g in book["groups"] if g.startswith("orbit"))
    names=list(book["groups"]) if history else [g for g in groups if g in book["groups"]]
    exports=list(book["exports"]) if history else [k for k in ("pilot","final") if k in book["exports"]]
    windows=[w for w,s in book["windows"].items() if s["fit"] in exports]
    tasks=[["h3_review"]]
    if history:
        tasks.append(["form_review","--publish"])
    tasks.append(["h3_publish","--only",*names])
    if history:
        tasks.extend([["h3_detail","pores","--pair","cast16","guided_cast16_high"],
                      ["h3_quality"],["h3_sensitivity"],["h3_light"]])
    tasks.append(["h3_feather"])
    if book.get("local48"):
        tasks.append(["h3_local"])
    tasks.extend(["h3_local","--chapter",chapter] for chapter in book.get("nativeWindows",{}))
    if exports:
        tasks.append(["h3_surfaces","--validate",*exports])
    if windows:
        tasks.append(["h3_material",*windows])
    if "sources" in book.get("published",{}):
        tasks.append(["h3_sources"])
    if "rearAudit" in book.get("published",{}):
        tasks.append(["h3_rear"])
    if "evidence" in book:
        tasks.append(["h3_report"])
    return tasks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history",action="store_true",help="Include the former camera and lighting studies")
    parser.add_argument("--plan",action="store_true",help="Print the offline work without reading private images")
    parser.add_argument("--check",action="store_true",help="Verify the live gallery and source hashes, without saving")
    args=parser.parse_args()
    book=bank.read(INDEX)
    tasks=direct(book,args.history)
    print("Offline · zero AI calls, downloads, retries or rentals")
    if args.plan:
        for name,*rest in tasks:
            print(name,*rest)
        return
    selected=list(book["groups"]) if args.history else next(r[2:] for r in tasks if r[0]=="h3_publish")
    jobs={job for k in selected for job in book["groups"][k]["jobs"]}
    for job in sorted(jobs):
        for file,expected in book["files"][job].items():
            if h3.digest(ROOT/job/file)!=expected:
                raise ValueError(f"Restore the exact {job}/{file}")
    pins=book.get("published",{})
    if "evidence" in book and h3.digest(HERE/"h3-evidence.json") != book["evidence"]:
        raise ValueError("Restore the pinned measurement summary")
    start=time.monotonic()
    if not args.check:
        with bank.updating(bank.REVIEW/"catalog.json") as catalog:
            catalog.setdefault("orla",{})
        for name,*rest in tasks:
            print("Replaying",name,flush=True)
            sp.run([sys.executable,HERE/(name+".py"),*rest],cwd=PROJECT,check=True,
                   env={**os.environ,"THRUM_OFFLINE":"1","HF_HUB_OFFLINE":"1"})
    if not pins:
        raise ValueError("No frozen review targets")
    verify(pins)
    verify_exports(book,next((r[2:] for r in tasks if r[0]=="h3_surfaces"),[]))
    print(f"Restored or checked {len(jobs)} source jobs in {time.monotonic()-start:.1f} s")


if __name__=="__main__":
    main()
