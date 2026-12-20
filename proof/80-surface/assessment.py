"""Audit one cast of *exported* neutral heads with fixed native measurements.

This does not fit a camera, resize an image or average views together. Run
make_heads.py with --export-all and without --quick to supply measurements.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from make_heads import CACHE_ROOT,HERE,ROOT,name,stages


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h=sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):
            h.update(chunk)
    return h.hexdigest()


def require(condition,reason):
    if not condition:raise ValueError(reason)


def flatten(case,stage,key,view,report):
    stats=report["rays"]
    supplied=stats["domain"]
    seen=stats["covered"]
    detail=stats["detail"]
    cap=stats["baseDisk"]
    require(supplied-seen==stats["missed"]["pixels"] and
            cap["fitted"]+cap["inside"]==seen, "Coverage identity failed")
    row=dict(person=case,stage=stage,export=key,view=view,domain=supplied,
             hit=seen,coverage=seen/supplied,missing=supplied-seen,spill=stats["spill"]["pixels"],
             capInside=cap["inside"],capOutside=cap["outside"],fittedCoverage=cap["fittedCoverage"],
             fittedDepthWithin=cap["depth"]["within"],outliers=stats["rangeOutliers"],
             noRange=stats["absentDepth"],noNormal=stats["absentNormal"],
             sharedDepthMedian=stats["depth"]["median"],sharedDepthP95=stats["depth"]["p95"],
             sharedAngleMedian=stats["surface"]["median"],sharedAngleP95=stats["surface"]["p95"],
             detailGain=detail["gain"],detailCosine=detail["alignment"],detailCoverage=detail["samples"]/detail["domain"],
             outlineMedian=stats["widths"]["rows"]["endpoints"]["median"],
             outlineP95=stats["widths"]["rows"]["endpoints"]["p95"],
             unsupportedContourMm=stats["layers"]["model"]["unmatchedMm"],
             missingContourMm=stats["layers"]["reference"]["unmatchedMm"],
             partialPixels=stats["seams"]["partial"],creasePixels=stats["creases"]["regions"]["pixels"],
             quietP95=stats["quiet"].get("p95"),quietMax=stats["quiet"].get("peak"))
    for channel,m in [*stats["agreement"].items(),("angle",stats["angle10"])]:
        require(m["agreeing"]<=m["covered"] and m["missing"]+m["covered"]==m["valid"],
                "Inconsistent pixel counts")
        require(abs(m["agreeing"]/m["valid"]-m["within"])<1.e-10,"Incorrect agreement denominator")
        for field in ("valid","covered","missing","median","p95","coveredP95","signedMedianObserved",
                      "tolerance","agreeing","within","passed"):
            row[channel+"_"+field]=m[field]
        for sign in ("near","far","holes"):
            row[channel+"_"+sign+"Patch"]=m[sign]["largest"]
            row[channel+"_"+sign+"Box"]=json.dumps(m[sign]["box"],separators=(',',':'))
    return row


def verify_mesh(cache,folder,case,seed,num):
    stamp=read(folder/"complete.json")
    card=read(folder/"card.json")
    from checked_build import verify_closure
    verify_closure(folder,card)
    source=read(cache/"source.json")
    names=stamp["recipe"]["ordering"]
    require(source["name"]==case and source["seed"]==seed and source["variant"]=="clean" and
            source["sheet"]==stamp["sheet"]==card["sheet"] and sha(cache/"source.json")==stamp["inputs"],
            "Capture mismatch")
    require(sha(ROOT/"sources"/case/"front.png")==stamp["portrait"] and
            sha(ROOT/"sources"/case/"recipe.json")==stamp["inputRecipe"],"Changed portrait or recipe")
    cal=cache/(stamp["calibration"]+"-calibration.json")
    require(sha(cal)==stamp["calibrationHash"],"Calibration changed")
    record=read(cal)
    require(card["range"]==record["range"] and card["cameras"]==record["cameras"],"Wrong cameras")
    require(len(names)==10 and len(set(names))==10 and card["stage"]==stamp["stage"]==num and
            card["used"]==names[:num] and set(card["inspections"])==set(names),"Missing stage or view")
    digest=sha256(json.dumps([stamp["recipeSource"],stamp["recipe"]],sort_keys=True).encode()).hexdigest()[:16]
    require(digest==card["solverKey"],"Invalid method fingerprint")
    glb=card["neutralGlb"]
    topo=glb["topology"]
    require(sha(folder/"head.glb")==glb["sha256"] and glb["viewerMesh"]==card["key"],"Wrong export")
    require(topo["closed"] and topo["components"]==1 and topo["euler"]==2 and
            not (topo["badEdges"] or topo["degenerate"] or glb["intersections"]) and
            card["trianglesOnly"] and card["joined"],"Invalid topology or shading")
    require(topo["faces"]==card["baseDisk"]["triangles"]+card["baseDisk"]["inferredFaces"],
            "Missing inference boundary")
    return stamp,card


def evaluate(case,seed,tag,steps,live=False):
    cache=CACHE_ROOT/"sheets"/case/f"{seed}-clean"
    rows=[]
    surfaces=[]
    fixed={}
    versions=set()
    work=read(cache/"live"/"work-steps.json")["steps"] if live else []
    by_step={card["stage"]:card for card in work}
    sources=read(cache/"source.json")
    limit=sha(HERE.parent/"78-depth"/"tolerances.json")
    for num in steps:
        folder=cache/f"{tag}-{num:02d}"/"sculpt"
        stamp,card=verify_mesh(cache,folder,case,seed,num)
        key=card["key"]
        if live:
            other=by_step[num]
            if card.get("refined"):
                from serve import history
                current=history(cache/"live"/"work-steps.json",full=True)["steps"][-1]
                require(other["key"]==card["parentKey"] and current.get("refined"),
                        "Parent or live refinement missing")
                other=current
            require(all(other[k]==card[k] for k in ("key","solverKey","cameras","range","sheet","neutralGlb")),
                    "The live comparison and saved evidence differ")
        surfaces.append(dict(export=key,stage=num,calibration=stamp["calibrationHash"],
                        closure=card.get("closure"),
                        solver=card["solverKey"],used=card["used"],glb=card["neutralGlb"],
                        baseFaces=card["baseDisk"]["inferredFaces"]))
        for view in stamp["recipe"]["ordering"]:
            r=read(folder/f"native-{view}.json")
            versions.add(r["comparison"])
            receipt=(r["source"],r["depthDomain"],r["normalDomain"])
            if view not in fixed:
                require(receipt[0]==sha(cache/"native"/(view+".npz")),"Source pack mismatch")
                fixed[view]=receipt
            require(r["limits"]==limit and r["view"]==view and r["export"]==key and
                    r["neutralGlb"]==card["neutralGlb"] and receipt==fixed[view] and
                    r["camera"]==card["cameras"][view] and r["portrait"]==card["cameras"]["front"] and
                    r["depthCalibration"]==card["range"][view],"Wrong export, sensor, mask, calibration or limits")
            row=flatten(case,num,key,view,r)
            row["drivesFit"]=view in card["used"]
            if live and (num-1 in steps or card.get("refined")):
                diff=other["changes"][view]
                require(diff["previous"]==by_step[num if card.get("refined") else num-1]["key"] and diff["current"]==key and
                        diff["common"]+diff["newlyCovered"]+diff["lost"]+diff["missingBoth"]==row["domain"],
                        "Stale change comparison")
                filename=diff["image"]
                require(sha(cache/"live"/filename)[:16]+".delta.png"==filename,"Stale change overlay")
            rows.append(row)
    require(len(versions)==1 and len({(x["solver"],x["calibration"]) for x in surfaces})==1,
            "The renderer, recipe or cameras changed during the sequence")
    return rows,dict(views=fixed,surfaces=surfaces,comparison=versions.pop(),limits=limit,
                     sheet=sources["sheet"],review=sources["review"],portrait=stamp["portrait"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('people',nargs='+',type=name)
    parser.add_argument('--tag',type=name,required=True)
    parser.add_argument('--stages',type=stages,default=[10])
    parser.add_argument('--seed',type=int,default=137)
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    reports={}
    table=[]
    for person in args.people:
        rows,proof=evaluate(person,args.seed,args.tag,args.stages,args.live)
        reports[person]=proof
        table.extend(rows)
    require(len({(p["comparison"],p["limits"],p["surfaces"][0]["solver"]) for p in reports.values()})==1,
            "Unmatched methods across characters")
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/"per-view.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (args.out/"exports.json").write_text(json.dumps(reports,indent=2,allow_nan=False)+"\n")
    print("Verified",len(reports)*len(args.stages),"GLBs,",len(table),"camera comparisons")
    for k in ("depth","local","fine","angle"):
        print(k,sum(x[k+"_passed"] for x in table),"of",len(table),"views pass")


if __name__=="__main__":
    main()

