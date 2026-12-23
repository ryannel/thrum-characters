"""Offline reproduction and evidence for the single-photo composite study."""
import argparse
import os
import subprocess
import sys

from h3_photo_maps import OUT, HERE, PHOTO, TRACED, read, sha, write_report, traced
import h3_tile_audit as tiles

PIN = "photo-composites.json"
NORMAL = ("body","basic","nested","balanced")
DEPTH = (*NORMAL,"short","long","period")
MENUS = ("photo-maps-study","nested-study","balanced-study","first-depth","period-study")


def run(name,*args):
    print("Replay",name,*args,flush=True)
    env = dict(os.environ,THRUM_OFFLINE="1",OPENBLAS_NUM_THREADS="1")
    subprocess.run([sys.executable,str(HERE/("h3_photo_"+name+".py")),*args],check=True,env=env)


def rebuild():
    from h3_photo_viewer import build
    run("support")
    run("normals","body")
    run("normals","basic")
    for key in NORMAL[2:]:
        run("composite",key)
    run("checks",*NORMAL)
    run("period")
    for key in DEPTH:
        run("depth",key)
    run("validation",*DEPTH)
    for menu,methods in zip(MENUS,(NORMAL[:2],NORMAL[:3],NORMAL[1:],NORMAL,("balanced","period")),strict=True):
        layers = ("normal","depth") if menu in MENUS[-2:] else ("normal",)
        write_report(OUT/(menu+".json"),build(methods,layers))


def record(key,signal):
    home = OUT/key
    data = read(home/(signal+".json"))
    check = read(home/(signal+"-checks.json"))
    files = {"png":signal+"16.png","field":signal+".npy","noDirect":signal+"-extended.png"}
    for m,filename in (("dispersion",signal+"-spread.png"),("dominant","normal-window.png")):
        if m in data:
            files[m] = filename
    if (data["image"]!=PHOTO or check["field"]!=data["field"] or
            any(data[m]!=sha(home/f) for m,f in files.items())):
        raise ValueError(f"Unverified {key} {signal}")
    if signal=="depth" and check["directions"]!=read(OUT/"balanced/normal.json")["field"]:
        raise ValueError("Check camera-space comparison inputs")
    stats = {k:data[k] for k in ("outline","visible","extended","bodyFallback","betweenDeg","betweenMm",
                                  "field","png","maxAngleDeg","maxErrorMicrons") if k in data}
    stats["log"] = sha(home/(signal+".json"))
    stats["checks"] = sha(home/(signal+"-checks.json"))
    stats["audit"] = {name:[r.get("mm",r.get("angle"))[:2],r["four"]["cos"],r["four"]["ratio"]]
                      for name,r in check["audit"].items()}
    if signal=="depth":
        stats["slopes"] = {name:r["degrees"][:2] for name,r in check["angles"].items()}
    else:
        stats["colour"] = {name:[r["count"],r["large"],r["severe"]] for name,r in check["edges"].items()}
    return stats


def report():
    from h3_publish import bank
    if not traced().any():
        raise ValueError("Missing subject")
    support = read(OUT/"support/outline.json")
    if support["outline"]!=TRACED or support["removed"]!=sha(OUT/"support/changes.png"):
        raise ValueError("Check photo outline provenance")
    menus = {}
    for key in MENUS:
        data = read(OUT/(key+".json"))
        files = [data["menu"],*data["keys"].values()]
        for digest in files:
            if sha(bank.BANK/"review"/(digest+".json"))!=digest:
                raise ValueError("Check saved viewer entries")
        menus[key] = data
    return dict(schema=1,image=PHOTO,outline=support,menus=menus,period=read(OUT/"photo-period.json"),
                normal={k:record(k,"normal") for k in NORMAL},depth={k:record(k,"depth") for k in DEPTH})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rebuild",action="store_true",help="Recompute all baseline and sensitivity experiments first")
    cli.add_argument("--check",action="store_true",help="Compare the data, metrics and menus to the saved proof")
    args = cli.parse_args()
    if tiles.audit()!=read(HERE/tiles.PIN):
        raise ValueError("Check the original acquisition")
    if args.rebuild:
        rebuild()
    evidence = report()
    if args.check:
        target = read(HERE/PIN)
        if target!=evidence:
            raise ValueError("Study changed in "+", ".join(k for k in evidence if evidence[k]!=target.get(k)))
    else:
        write_report(OUT/PIN,evidence)
    print("Normal",evidence["normal"]["balanced"]["field"],"depth",evidence["depth"]["period"]["field"])
