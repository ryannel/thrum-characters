"""Show each finger target and the sampled position beside the exported surface."""
import argparse

from h3_registered_inspection import publish as registered, front, cuts
from h3_bends_inspector import PIN as SOURCE, displacement
from h3_seams_audit import MENU, RESERVED, FILE, LABELS
from h3_seams_contacts import FILE as CONTACTS, KEYS, PARENT

PIN = "seams-study.json"


def publish(pin, reserve, checks, contacts):
    def update(study,links,v,model,prior,hit,z,z0):
        m = study["nativeMaps"]
        if contacts["photo"]!=m["photo"] or contacts["samples"]!=m["samples"]:
            raise ValueError("Check finger sensors")
        for key in KEYS:
            name = study["balance"][key]["mesh"]
            if (checks["methods"][key]["mesh"]!=name or contacts["meshes"][key]!=name or
                    checks["fans"][key]["shift"]!=study["pairs"]["fans"][key]["shift"]):
                raise ValueError("Different contact comparison")
        for name in ("hand0","hand1"):
            layer = contacts["layers"][name]
            if layer["box"]!=m["items"][name]["box"] or layer["counts"][2]!=contacts["hands"][name]["visible"]:
                raise ValueError("Check input layer")
            m["inputs"]["local"][name]["contacts"] = layer
        study["refinement"] = dict(links,contacts=contacts["hands"],**displacement(v,model,prior,hit,z,z0))
    return registered(pin,reserve,SOURCE,PARENT,LABELS,update)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = cuts.HERE if args.check else front.DEST
    result = publish(*(cuts.read(base/file) for file in (MENU,RESERVED,FILE,CONTACTS)))
    if args.check:
        if result!=cuts.read(base/PIN):
            raise ValueError("Different finger comparison")
    else:
        cuts.atomic(base/PIN,cuts.encode(result))
    print("Finger comparison",result["report"])
