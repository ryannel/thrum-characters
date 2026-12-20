"""One reviewed turntable → a neutral sculpt. Offline, one process per sheet."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE_ROOT = ROOT / ".cache/surface80"


def name(text):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", text):
        raise argparse.ArgumentTypeError("Use a simple character or run name")
    return text


def stages(text):
    if text == "all":
        return list(range(1,11))
    values = [int(x) for x in text.split(",")]
    if not values or values != sorted(set(values)) or not 1 <= values[0] <= values[-1] <= 10:
        raise argparse.ArgumentTypeError("Use 1 through 10 in increasing order")
    return values


def fingerprint(files):
    digest = sha256()
    for path in sorted(files):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def signature():
    """Fingerprint source for workers and caches, including native kernels."""
    files = []
    for folder in (ROOT/"pipeline",ROOT/"pipeline/depth",ROOT/"pipeline/depth/shell",ROOT/"pipeline/clay"):
        files.extend(p for p in folder.iterdir() if p.suffix in (".py",".cc",".c",".h",".cpp",".hpp"))
    for stem in ("make_heads","checked_build","single","joining","neutral_shape","shape_check","sky","low_view",
                 "run_pair","front","third","checkpoint","oblique","bearing"):
        files.append(HERE/(stem+".py"))
    return fingerprint(files)


def stamp_build(s,recipe,cal,stage):
    from run_pair import CACHE
    from banana import sha
    inputs=ROOT/"sources"/s.name
    return dict(sheet=s.raw["inputs"]["sheet"],calibration=cal,recipe=recipe,stage=stage,
                recipeSource=signature(),inputs=sha(CACHE/"source.json"),
                calibrationHash=sha(CACHE/(cal+"-calibration.json")),
                startingCameras=sha(s.cal/"cameras.json"),identity=sha(s.path/"source.json"),
                portrait=sha(inputs/"front.png"),inputRecipe=sha(inputs/"recipe.json"))


def calibrate(s, fit, *, fresh=False):
    """Match source to source. No candidate geometry enters the camera fit."""
    from run_pair import decoded, CACHE, read, save
    from third import ORDER
    from joining import exposures
    from shape_check import plates
    from depth.shell.calibrate import bundle
    from depth.shell.optics import recover
    from bearing import corrections, in_frame, composed, initial_cameras
    overrides = corrections(s)
    shell = ROOT / "pipeline/depth/shell"
    base = dict(sheet=s.raw["inputs"]["sheet"], packs=[s.raw["views"][k]["pack"] for k in ORDER],
                camera=s.raw["calibration"], fit=fit, code=fingerprint([
                    shell/"calibrate.py",shell/"optics.py",HERE/"joining.py",HERE/"low_view.py",
                    HERE/"shape_check.py",HERE/"run_pair.py",HERE/"oblique.py",HERE/"bearing.py"]))
    if overrides:
        base["overrides"] = overrides
    tag = "optics-" + sha256(json.dumps(base,sort_keys=True).encode()).hexdigest()[:16]
    out = CACHE / (tag+"-calibration.json")
    if fresh or not out.exists():
        card = dict(used=ORDER, cameras=initial_cameras(s, ORDER, overrides),
                    sheet=base["sheet"], overrides=overrides)
        stage = tag+"-start"
        images = [replace(e, z=in_frame(e.z, overrides.get(e.name))) for e in exposures(s,card)]
        _, coarse = bundle(images,s.fixture.span,debug=True)
        del images
        if overrides:
            coarse["overrides"] = overrides
        save(CACHE/(stage+"-calibration.json"),coarse)
        samples = [replace(e, z=in_frame(decoded(s, e.name)["raw"], overrides.get(e.name)))
                   for e in plates(s,stage)]
        data = recover(samples,s.fixture.span,debug=True,**fit)
        if overrides:
            data["overrides"] = overrides
            for key, change in overrides.items():
                data["range"][key] = composed(data["range"][key], change)
        data["source"] = base
        temp = out.with_suffix(".next")
        save(temp,data)
        if out.exists() and read(temp)!=read(out):
            # Preserve the frozen measurement when a new calibration differs.
            trial = tag+"-"+sha256(temp.read_bytes()).hexdigest()[:16]
            temp.replace(CACHE/(trial+"-calibration.json"))
            return trial
        temp.replace(out)
    elif read(out)["source"] != base:
        raise ValueError("Stale camera record")
    return tag


def prepare(person,args):
    from run_pair import inputs, CACHE, load, prepare_cell, decoded, read
    from third import ORDER
    from publish_step import WEB
    if not (CACHE/"source.json").exists():
        if not args.review:
            raise ValueError("Need a reviewed single sheet with maps, or --review for first use")
        from single import prepare as register
        register(person,args.seed,args.review,"clean")
    s = inputs(person)
    if s.target != "single" or s.old or s.close or s.variant != "clean":
        raise ValueError("Need one unrestricted, reviewed, hairless sheet")
    if args.review and read(CACHE/"source.json")["review"] != args.review:
        raise ValueError("Unexpected review")
    for k in ORDER:
        try:
            load(s,k)
        except FileNotFoundError:
            load(s,k,build=True)
        try:
            decoded(s,k)
        except FileNotFoundError:
            prepare_cell(s,k)
            decoded(s,k)
    if not (WEB/"steps.json").exists():
        from board import first
        first(s,register=False)
    else:
        from trace_sheet import check
        check(s)
    if args.show:
        from board import activate
        activate(s)
    return s


def build(s, recipe, tag, cal, images, count, args):
    from run_pair import CACHE, read, save
    from neutral_shape import write, note, from_viewer
    from clay.neutral import neutral
    from clay.sculpt import reconstruct
    from clay.neutral_export import write as export
    from native_shape import inspect
    start = time.monotonic()
    dest = CACHE/tag/"sculpt"
    stamp = stamp_build(s,recipe,cal,count)
    solver_key=sha256(json.dumps([stamp["recipeSource"],recipe],sort_keys=True).encode()).hexdigest()[:16]
    print(s.name,tag,cal,"fitting",count,"of",len(images),flush=True)
    receipt = dest/"complete.json"
    if receipt.exists() and read(receipt)!=stamp:
        raise ValueError(f"{dest} belongs to a different build. Choose a new --tag")
    cached = args.resume and receipt.exists()
    if cached:
        card = read(dest/"card.json")
        from banana import sha
        if card.get("neutralGlb") and sha(dest/"head.glb") != card["neutralGlb"]["sha256"]:
            raise ValueError("Stale neutral GLB")
        if (card.get("solverKey")!=solver_key or card["sheet"]!=stamp["sheet"] or
            card["stage"]!=count or card.get("used")!=[e.name for e in images[:count]] or
            card["cameras"]!={e.name:e.camera.record() for e in images} or
            card["range"]!=read(CACHE/(cal+"-calibration.json")).get("range",{})):
            raise ValueError("Saved card does not match these inputs")
        v,t = from_viewer(s,card)
    else:
        v,t,n,initial = neutral(ROOT/"sources"/s.name,s.path,s.cal,images[:count],debug=True)
        v,t,n,log,exterior = reconstruct(v,t,n,images,s.fixture.span,recipe["steps"],
                                        used=count,debug=True)
        card = write(s,dest,images,v,t,n,[initial,*log],exterior=exterior,calibration=cal)
        card.update(used=[e.name for e in images[:count]],stage=count,solver=recipe["method"],solverKey=solver_key,
                    title=f"{count} of {len(images)} views",description=(
                    "The full sheet establishes cameras, starting shape and neck opening. " +
                    ("One view drives the surface fit. Other angles show predictions." if count==1 else
                     f"{count} views drive the surface fit. Other angles show predictions." if count<len(images) else
                     "All views contribute to this surface.")))
        v,t = from_viewer(s,card)
        note(s,images,card,dest/"search.json")
    if (count==len(images) or args.export_all) and not card.get("neutralGlb"):
        from sky import light_neutral
        light_neutral(card,v,t,s.fixture.span)
        disk=card.get("baseDisk")
        if disk:
            from depth.shell.base_disk import detach
            from clay.neutral_export import verify
            # Verify that a genuine open edge suitable for attachment can be
            # recovered by dropping only the explicitly inferred triangles.
            verify(*detach(v,t,disk),attachment=True)
        card["neutralGlb"] = export(dest/"head.glb",v,t,key=card["key"],sheet=card["sheet"],
                                    attachment=not disk)
        card.pop("inspections",None)
        cached=False
    save(dest/"card.json",card)
    save(dest/"complete.json",stamp)
    if not args.quick:
        card = inspect(s,tag,full=True,resume=cached,live=False)
    print("Geometry only" if args.quick else "Checked",s.name,count,card["key"],"seconds",round(time.monotonic()-start,1),dest,flush=True)
    return card



def surface_plates(s, cal, recipe):
    """Keep raw ordering separate from the range used to move the surface."""
    from shape_check import plates
    images = plates(s, cal)
    if not recipe.get("orderContours", False):
        return images
    from bearing import calibrated
    from depth.shell.contour_layers import Ordering
    from run_pair import CACHE, decoded, measurement, read

    transforms = read(CACHE / (cal + "-calibration.json"))["range"]
    result = []
    for e in images:
        measured = measurement(s.native, e.name, s.raw)
        raw = calibrated(decoded(s, e.name)["raw"], transforms[e.name])
        use = e.domain & measured.valid
        # The low view can show closed eyes. Preserve both pre- and
        # post-calibration protections on this camera's evidence.
        if e.name == "below":
            use &= e.valid
        result.append(replace(e, ordering=Ordering(raw, use)))
    return result


def run(args):
    from third import ORDER
    from neutral_shape import display_steps
    import cv2
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    recipe = json.loads(args.recipe.read_text())
    if tuple(recipe["ordering"]) != ORDER:
        raise ValueError("Check capture order")
    s = prepare(args.people[0],args)
    cal = calibrate(s,recipe["fit"],fresh=args.recalibrate)
    images = surface_plates(s,cal,recipe)
    if any(op=="recess" for op,_ in recipe["steps"]):
        from shape_check import with_tone
        images=with_tone(s,images)
    if tuple(e.name for e in images) != ORDER:
        raise ValueError("Optical registration reordered the sheet")
    series = []
    for count in args.stages:
        card = build(s,recipe,f"{args.tag}-{count:02d}",cal,images,count,args)
        if series and series[-1]["stage"]+1 == count:
            from contribution import measure
            card["changes"] = measure(s,series[-1],card)
        else:
            card.pop("changes",None)
        series.append(card)
        if args.show:
            publish_series(s,series,args.stages[-1])


def merge_series(old, fresh, last):
    """Retain other stages only for identical evidence and solver code."""
    if not old:
        return fresh
    latest=fresh[-1]
    fields=("solverKey","sheet","cameras","range")
    if not latest.get("solverKey") or any(
            x.get(k)!=latest.get(k) for x in old+fresh for k in fields):
        return fresh if latest["stage"]==last else None
    by_stage={x["stage"]:dict(x) for x in old+fresh}
    result=[]
    for i,card in sorted(by_stage.items()):
        if card.get("changes") and (not result or result[-1]["stage"]+1!=i or
                any(d.get("previous")!=result[-1]["key"] for d in card["changes"].values())):
            card.pop("changes")
        result.append(card)
    return result


def publish_series(s,series,last):
    """Keep the finished sculpt selectable while earlier steps are rebuilt."""
    from neutral_shape import display_steps,WEB,read
    from contribution import measure
    path=WEB/"work-steps.json"
    old=read(path)["steps"] if path.exists() else []
    result=merge_series(old,series,last)
    if result is None:
        return
    for previous,current in zip(result,result[1:]):
        if not current.get("changes") and current["stage"]==previous["stage"]+1:
            current["changes"]=measure(s,previous,current)
    display_steps(s,result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("people",nargs="+",type=name)
    parser.add_argument("--seed",type=int,default=137)
    parser.add_argument("--review",help="approved colour review hash when preparing new input")
    parser.add_argument("--recipe",type=Path,default=HERE/"recipe.json")
    parser.add_argument("--tag",default="neutral",type=name)
    parser.add_argument("--stages",type=stages,default=[10],help="all, or comma-separated numbers from 1 to 10")
    parser.add_argument("--recalibrate",action="store_true",help="recompute even matching camera records")
    parser.add_argument("--export-all",action="store_true",help="also retain intermediate GLBs")
    parser.add_argument("--quick",action="store_true",help="omit the full pixel check for development")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--show",action="store_true",help="update this sheet in the local work viewer")
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return run(args)
    if args.review and len(args.people)!=1:
        parser.error("Use --review with one subject")
    for person in args.people:
        directory = CACHE_ROOT / "sheets" / person / f"{args.seed}-clean"
        paths = [HERE,ROOT/"proof/78-depth",CACHE_ROOT/"deps"]
        env = dict(os.environ,THRUM_MERGE_CACHE=str(directory),THRUM_MERGE_REPORT=str(directory/"verified"),
                   THRUM_OFFLINE="1",MPLCONFIGDIR=str(ROOT/".cache/mpl"),PYTHONPATH=os.pathsep.join(map(str,paths)),
                   OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONHASHSEED="0")
        cmd = [sys.executable,"-u",str(Path(__file__).resolve()),person,"--worker","--recipe",
               str(args.recipe.resolve()),"--tag",args.tag,"--seed",str(args.seed),
               "--stages",",".join(map(str,args.stages))]
        if args.review:
            cmd.extend(["--review",args.review])
        cmd.extend("--"+k.replace("_","-") for k in ("resume","quick","recalibrate","show","export_all")
                   if getattr(args,k))
        subprocess.run(cmd,check=True,env=env,cwd=ROOT)


if __name__ == "__main__":
    main()
