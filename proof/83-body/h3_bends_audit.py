"""Extend the audited front with the bend comparison and the independent depth split."""
import argparse
import numpy as np
import h3_shift_audit as prior
import h3_banks_audit as parent
from h3_bends_edges import edges
from h3_sample_review import read_build, BANK
from h3_bends_review import LABELS, PIN, HERE, front, atomic, read, encode, fit, control
from h3_bends_reserve import PIN as RESERVED
from h3_relief_profiles import measure, SURFACES

FILE = "bends-checks.json"
MENU = "bends-sections-study.json"
SIGNED = "bends-sections.json"


def audit(pin, sections, reserve):
    if (pin["source"]!=reserve["photo"] or pin["samples"]!=reserve["samples"] or
            reserve["train"]["offsets"]!=[0,2] or reserve["test"]["offsets"]!=[1,3] or
            reserve["methods"]["banks"]!=read(HERE/parent.RESERVED)["methods"]["banks"]):
        raise ValueError("Check offset controls")
    study = prior.diagonal.experiment()
    _,mesh,_ = control(study,"banks","banks")
    view = study.trial.view
    frame = dict(shape=view.z.shape,camera=view.camera.record())
    allow = np.zeros(len(mesh.xyz),bool)
    for name in fit.REGIONS:
        field,_,box = study.fields[name]
        h,w = field.shape[:2]
        camera = fit.crop_camera(frame,fit.SIZE,box,(h,w))
        x,y,_ = camera.project(mesh.xyz).T
        allow |= (x>3)&(y>3)&(x<w-4)&(y<h-4)
    allow[fit.pinned.boundary(mesh.faces,len(allow))] = False
    patch = dict(keys=LABELS,mesh=mesh,allow=allow)
    inspect,inferred = prior.audit(study,pin,reserve["methods"],patch=patch)
    previous = read(HERE/parent.FILE)
    result,paper = prior.compare(pin,study=study,refined=tuple(LABELS),prior=previous,
                                 audited=read(HERE/parent.MENU),adjacent=inspect,inferred=inferred)
    table = read_build(BANK,pin["report"])["front"]
    models = {k:front.restore(table["methods"][k])[1] for k in LABELS}
    result["turns"] = edges(study,dict(banks=mesh,**models))
    before = previous["geometry"]["banks"]
    for key in LABELS:
        record = result["geometry"][key]
        row = result["fans"][key]["shift"]
        if (record!=before or row["rimChange"] or
                row["parts"]["head"]!=previous["fans"]["banks"]["shift"]["parts"]["head"]):
            raise ValueError("Changed a protected outline, jaw or head")
    return result,prior.publish(paper,sections,read(HERE/parent.MENU))


def run(cli_description,entry,methods,main,pin_file,signed_file,reserve_file,checks_file,menu_file):
    cli = argparse.ArgumentParser(description=cli_description)
    cli.add_argument("--check",action="store_true")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--sections-only",action="store_true")
    mode.add_argument("--resume",action="store_true")
    args = cli.parse_args()
    base = HERE if args.check else front.DEST
    pin = read(base/pin_file)
    if pin["choice"]!=main or (args.check and args.resume):
        cli.error("Use the bend selection and recompute sections when checking")
    sections = read(base/signed_file) if args.resume else measure(pin,methods)
    if sections["meshes"]!={k:pin["methods"][k]["mesh"] for k in methods}:
        raise ValueError("Different signed relief comparisons")
    if args.check:
        if sections!=read(HERE/signed_file):
            raise ValueError("Different measured profiles")
    else:
        atomic(base/signed_file,encode(sections))
    if not args.sections_only:
        result,paper = entry(pin,sections,read(base/reserve_file))
        if args.check:
            if result!=read(HERE/checks_file) or paper!=read(HERE/menu_file):
                raise ValueError("Different whole-body audit")
        else:
            atomic(base/checks_file,encode(result))
            atomic(base/menu_file,encode(paper))
        print("Front sections",paper["report"])


PROFILES = (*SURFACES,*parent.parent.profile.LABELS,*parent.parent.LABELS,*parent.LABELS,*LABELS)

if __name__=="__main__":
    run(__doc__,audit,PROFILES,fit.MAIN,PIN,SIGNED,RESERVED,FILE,MENU)
