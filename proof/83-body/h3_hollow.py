"""Rebuild just the chosen open Orla front from the original saved measurements."""
import argparse
from functools import partial
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

import h3_contact_review as contact
import h3_confirmed_review as local
import h3_coupled_review as camera_fit
import h3_edge_detail as detail
import h3_line_detail as line
import h3_fan_fit as body
import h3_diagonal_review as diagonal
import h3_tangent_review as fine
import h3_grazing_fit as steep
import h3_neck_fit as neck
import h3_chin_fit as chin
import h3_broad_fit as body_range
import h3_web_fit as fingers
import h3_perimeter_fit as outline
import h3_arc_fit as arcs
import h3_patch_fit as local_range
import h3_opening_fit as openings
import h3_scalp_fit as crown
import h3_shift_fit as shift
import h3_relief_fit as folds
from h3_fan_review import repeated_depth
from h3_sample_review import start, read_front, read, HERE, Cache, front, atomic, encode, digest
from depth.rays import face_geometry
from sculpt.surface import Surface

STAGES = (("coupled","paired"),("jaw","follow"),("confirmed","bounded"),("edge","fixed"),
          ("line","lines"),("fan","cycle"),("diagonal","corner"),("tangent","tangent"),
          ("grazing","protect"),("neck","adaptive"),("chin","inset"),("broad","shared"),("web","web"),
          ("perimeter","perimeter"),("arc","arcs"),("patch","headrange"),("opening","opening"),
          ("scalp","scalp"),("shift","guardedshift"),("profile","hinges"))


def stages(through):
    if through is None:
        return STAGES
    if through=="sides":
        return (*stages("bends"),("seams","sides"))
    if through=="bends":
        return (*stages("banks"),("bends","bends"))
    if through=="banks":
        return (*stages("joint"),("banks","banks"))
    if through=="joint":
        return (*STAGES,("joint","joint"))
    if through=="safespan":
        # The two final fits share a parent. Never apply both in sequence.
        return (*STAGES[:-1],("profile","safespan"))
    for i,(_,key) in enumerate(STAGES):
        if key==through:
            return STAGES[:i+1]
    raise ValueError("Unknown front stage")


class Front(contact.Study):
    """Use the original form() without opening any previous study or mesh."""

    def __init__(self, cache, *, reserve=None):
        solver,pins,_,token,plan = start("feather")
        self.cache,self.solver,self.pins,self.plan = cache,solver,pins,plan
        self.pin = read(HERE/"diagonal-fit.json")
        if (self.pin["samples"]!=token or self.pin["source"]!=plan["image"] or
                plan["image"]!=pins["image.png"]):
            raise ValueError("Restore the pinned Revised front and the original predictions")
        if reserve is not None:
            self.solver,token = reserve(solver,plan,token)
            solver = self.solver
            if token==self.pin["samples"]:
                raise ValueError("A subset of the observations needs a separate cache")
            self.pin = dict(self.pin,samples=token)
        self.photo = photo = read_front(solver.spec)
        amount,estimate = camera_fit.coupled.estimate(photo,solver)
        self.trial,self.optics = contact.sensor.calibrate(photo,solver,amount)
        camera = self.trial.view.camera
        ref = read(HERE/"coupled-fit.json")["optics"]
        if reserve is None and (self.optics["camera"]!=ref["camera"] or estimate!=ref["slopeFit"]):
            raise ValueError("Different camera from the saved front")
        self.chart,self.initial,self.anchor = contact.sensor.anchor(cache,photo,camera,solver,token,pins)
        self.fields = contact.support.detail.directions(solver,plan)
        shape = self.chart.z.shape
        def slopes(n,box=None):
            return contact.ray_height.slopes(camera,n,shape,size=contact.fit.SIZE if box else None,box=box)[0]
        self.windows = {k:(slopes(n,box),turn,box) for k,(n,turn,box) in self.fields.items()}
        self.detail = SimpleNamespace(folder=solver.folder,data=dict(normal1536=slopes(solver.data["normal1536"])))
        hands = list(contact.tracks.windows(solver,photo.view))
        self.paths = contact.tracks.locate(photo.view,hands)
        self.fine = slopes(contact.tracks.details(photo.view,hands))
        floor = contact.support.contour.outline(photo,test_floor=True)
        shadow = contact.reject_floor(floor,photo.joints,self.fields)
        ankle = int(np.floor(photo.joints[13:15,1].min()))
        with Image.open(solver.folder/"image.png") as original:
            colour = np.asarray(original.convert("RGB"))
        self.contact,self.sensors = contact.margin.classify(floor,shadow,colour,ankle,self.fields)


def rays(view, mesh, mask, mean):
    ids,_,z = view.render(mesh.xyz,mesh.faces)
    hit = ids>=0
    if not np.array_equal(hit,mask):
        raise ValueError("Different measured rays")
    seen = hit&view.valid
    n = face_geometry(mesh.xyz,mesh.faces)[0] @ view.camera.R.T
    normal = np.einsum("ij,ij->i",n[ids[seen]],view.normal[seen])
    angular = np.degrees(np.arccos(normal.clip(-1.,1.))).astype("f")
    angle = front.quality.bins(angular,front.quality.NORMAL)[0]
    depth = front.quality.bins(z[seen]-view.z[seen],front.quality.DEPTH)[0]
    repeat = front.quality.bins(z[seen]-mean[seen],front.quality.DEPTH)[0]
    def passed(x):
        return [int(np.sum(x<=i)) for i in range(3)]
    both = np.maximum(angle,depth)
    return dict(valid=int(view.valid.sum()),measuredMissing=int((view.valid&~hit).sum()),
                normal=passed(angle),depth=passed(depth),offset=passed(repeat),both=passed(both),
                allThree=passed(np.maximum(both,repeat)))


def signed(path, key, model, support, expected):
    target = path/(key+".glb")
    model.export(target,support)
    if digest(target)+".glb"!=expected:
        raise ValueError("Different GLB at "+key)
    return Surface.reload(target)


def rebuild(tmp, cache, log, through=None):
    studio = Front(cache)
    log("Registered the original photo and fitted the camera")
    view = studio.trial.view
    records = {key:read(HERE/(doc+"-fit.json"))["methods"][key] for doc,key in stages(through)}
    hashes = {}
    def check(key, model, support, *_):
        expected = records[key]["mesh"]
        result = signed(tmp,key,model,support,expected)
        hashes[key] = expected
        log("Verified "+key+" · "+expected[:10])
        return result

    final = stages(through)[-1][1]
    mesh,results,topology,chart = assemble(studio,check,through=final)
    if any(v!=records[final][k] for k,v in results.items()):
        raise ValueError("Different measurements on the reloaded surface")
    return dict(photo=studio.pin["source"],samples=studio.pin["samples"],stages=hashes,choice=final,
                camera=view.camera.record(),topology=topology,projection=chart,quality=results)


def assemble(studio,check,*,compare_average=False,through="tangent"):
    """Run the same sequence on the production inputs or on a reserved-depth split."""
    view,mask = studio.trial.view,studio.contact
    z,note = camera_fit.coupled.anchor(studio,**camera_fit.OPTIONS["paired"])
    stamp,flags = check("paired",*studio.form("paired",z,mask,sensors=studio.sensors,note=note))
    inputs = local.fold.inputs(studio)
    def jaw(sheet,support):
        return local.fold.fit(view,sheet,support,mask,inputs,separate=True,follow=True,length=.012)
    primary,support = check("follow",*jaw(stamp,flags))
    z,note = local.bounded(studio)
    second,flags,_,_ = studio.form("bounded",z,mask,sensors=studio.sensors,note=note,
                                  refine=partial(local.detail.refine,adaptive=True))
    other,flags = check("bounded",*jaw(second,flags))
    if not np.array_equal(support,flags):
        raise ValueError("Different support labels")
    fixed,ring = detail.interior(view.camera,primary,other)
    fixed,support = check("fixed",fixed,support)
    span = len(stamp.xyz),len(primary.xyz)
    del stamp,primary,second,other,flags
    evidence = line.evidence(studio,incidence=False)
    lines,local_marks = check("lines",*detail.refine(studio,fixed,support,ring,subdivide=True,evidence=evidence))
    chart,active = body.select(view,lines,mask,[r[2] for r in studio.fields.values()])
    mean = repeated_depth(studio.solver,view)
    job = body.Fit(lines,local_marks,mask,chart,active,view,mean)
    if compare_average:
        check("average",*job.solve("average"))
    measured,marks = check("cycle",*job.solve("cycle"))
    del job
    proposal = diagonal.solve(studio,measured,marks,diagonal.squares(studio,measured),"corner")
    mesh,marks = check("corner",*proposal)
    proposal = fine.solve(studio,"tangent",(None,fixed,support),(None,lines,local_marks),(None,mesh,marks))
    mesh,marks = check("tangent",*proposal)
    # The historical depth reserve ends at tangent. Its extensions repeat
    # the same local experiment on a separate pair of offsets.
    if through!="tangent":
        mesh,marks,proposal = refine(studio,check,mesh,marks,span,through)
    intended = proposal[2]
    fitted = front.geometry(view,mask,int((view.valid&~mask).sum()))
    topology,chart = contact.files.verify(fitted,mesh,intended)
    if contact.files.witness(mesh,view)!=contact.files.witness(proposal[0],view):
        raise ValueError("Different first hits after reload")
    return mesh,rays(view,mesh,mask,mean),topology,chart


def refine(studio,check,mesh,marks,span,through):
    """Continue an exported tangent front, including on the reserved-offset run."""
    for _,name in stages(through)[len(stages("tangent")):]:
        if name=="protect":
            job = steep.solve(studio,mesh,marks,steep.patch(studio,mesh),name)
        elif name=="adaptive":
            job = neck.solve(studio,mesh,marks,neck.patch(studio,mesh),name)
        elif name=="inset":
            job = chin.solve(studio,mesh,marks,span,name)
        elif name=="shared":
            job = body_range.solve(studio,mesh,marks,body_range.region(studio,mesh),name)
        elif name=="web":
            job = fingers.solve(studio,mesh,marks,name)
        elif name=="perimeter":
            job = outline.solve(studio,mesh,marks,outline.region(studio,mesh,marks),name)
        elif name=="arcs":
            job = arcs.solve(studio,mesh,marks,arcs.inspect(studio),name)
        elif name=="headrange":
            job = local_range.solve(studio,mesh,marks,local_range.region(studio,mesh),name)
        elif name=="opening":
            job = openings.solve(studio,mesh,marks,openings.region(studio,mesh,marks),name)
        elif name=="scalp":
            job = crown.solve(studio,mesh,marks,crown.region(studio,mesh,marks),name)
        elif name=="guardedshift":
            job = shift.solve(studio,mesh,marks,shift.region(studio,mesh),name)
        elif name in ("safespan","hinges"):
            job = folds.solve(studio,mesh,marks,name)
        elif name=="sides":
            import h3_seams_fit
            job = h3_seams_fit.solve(studio,mesh,marks,name)
        elif name=="bends":
            import h3_bends_fit
            job = h3_bends_fit.solve(studio,mesh,marks,name)
        elif name=="banks":
            import h3_banks_fit
            job = h3_banks_fit.solve(studio,mesh,marks,span,name)
        elif name=="joint":
            import h3_joint_fit
            job = h3_joint_fit.solve(studio,mesh,marks,name)
        else:
            raise ValueError("No fit for "+name)
        mesh,marks = check(name,*job)
        if name==through:
            return mesh,marks,job
    raise ValueError("Unknown front stage")


def check_saved(through=None):
    """Verify the saved mesh and its receipt without running a solve."""
    doc,name = stages(through)[-1]
    reference = read(HERE/(doc+"-fit.json"))
    row = reference["methods"][name]
    root = front.DEST/"hollow"
    target = root/row["mesh"]
    if digest(target)+".glb"!=row["mesh"]:
        raise ValueError("Restore the selected surface")
    record = read(target.with_suffix(".json"))
    hashes = {k:read(HERE/(doc+"-fit.json"))["methods"][k]["mesh"] for doc,k in stages(through)}
    required = {"valid","measuredMissing","normal","depth","offset","both","allThree"}
    if (record["stages"]!=hashes or record["choice"]!=name or record["photo"]!=reference["source"] or
            record["samples"]!=reference["samples"] or
            record["quality"]!={k:row[k] for k in required} or
            record["camera"]!=read(HERE/"coupled-fit.json")["optics"]["camera"]):
        raise ValueError("Wrong front, camera, inputs, stages or measurements")
    surface,_ = Surface.reload(target)
    if surface.topology()!=record["topology"]:
        raise ValueError("Different topology")
    return target


def report(target,through=None):
    print(target)
    doc,key = stages(through)[-1]
    selected = HERE/({"safespan":"profile-base","hinges":"source-study"}.get(key,doc+"-study")+".json")
    if selected.is_file():
        f = read(selected)
        if f["methods"][f["choice"]]["mesh"]==target.name:
            print("http://127.0.0.1:5204/sculpt/?walk="+f["report"]+"&run="+f["choice"]+"&mode=clay")


def run(fresh=False,through=None):
    before = time.monotonic()
    def log(message):
        print(f"{time.monotonic()-before:6.1f}s  {message}",flush=True)
    root = front.DEST/"hollow"
    root.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        path = Path(directory)
        cache = Cache(path if fresh else root,False)
        result = rebuild(path,cache,log,through)
        if fresh and any(r["state"]!="build" for r in cache.trace):
            raise ValueError("Expected new solves for all heights")
        name = result["choice"]
        target = root/result["stages"][name]
        atomic(target,(path/(name+".glb")).read_bytes())
        atomic(target.with_suffix(".json"),encode(result))
    log("Verified the open front. No next view was fitted.")
    report(target,through)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_mutually_exclusive_group()
    actions.add_argument("--check",action="store_true",help="Verify the saved mesh and measurements without rebuilding.")
    actions.add_argument("--fresh",action="store_true",help="Recompute all depth fits with an empty temporary cache.")
    actions.add_argument("--plan",action="store_true",help="List the selected stages without fitting or writing a surface.")
    cli.add_argument("--through",choices=["scalp","guardedshift","safespan","hinges","joint","banks","bends","sides"],
                     help="Choose the last front fit. Use sides to include the split fingers.")
    args = cli.parse_args()
    if args.plan:
        print("Revised front · offline · no new predictions\n"+" → ".join(k for _,k in stages(args.through)))
        print("Allow about five minutes on the development Mac for an empty-cache rebuild.")
    elif args.check:
        report(check_saved(args.through),args.through)
    else:
        run(args.fresh,args.through)
