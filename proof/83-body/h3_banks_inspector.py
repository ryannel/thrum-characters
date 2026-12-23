"""Show the latest registered mesh with unchanged raw, preview and solver inputs."""
import argparse

import h3_front_sections as cuts
from h3_registered_inspection import publish as registered, front
from h3_banks_audit import MENU, RESERVED
from h3_joint_inspector import PIN as SOURCE
from h3_banks_local import FILE as PROBE, PIN as FIT

PIN = "banks-study.json"


def publish(pin,reserve,probe,fit):
    def update(study,links,*_):
        if (probe["export"]!=fit["report"] or probe["source"]!=dict(mesh=links["parent"],
                photo=pin["source"],samples=pin["samples"],camera=study["optics"]["camera"])):
            raise ValueError("Check jaw analysis and original mesh")
        for key in links["reserve"]:
            if probe["jaw"]["methods"][key]["mesh"]!=study["balance"][key]["mesh"]:
                raise ValueError("Different inspected surface")
        study["banks"] = dict(links,jaw=probe["jaw"])
    report = registered(pin,reserve,SOURCE,"joint",("boundedbanks","banks"),update)
    return dict(report,jaw=probe["export"])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = cuts.HERE if args.check else front.DEST
    result = publish(cuts.read(base/MENU),cuts.read(base/RESERVED),cuts.read(base/PROBE),cuts.read(base/FIT))
    if args.check:
        if result!=cuts.read(base/PIN):
            raise ValueError("Different jaw comparison")
    else:
        cuts.atomic(base/PIN,cuts.encode(result))
    print("Jaw comparison",result["report"])
