"""Expose the exact change in exported heights and the edge comparisons in the viewer."""
import argparse
import numpy as np

from h3_registered_inspection import publish as registered, front, cuts
from h3_banks_inspector import PIN as SOURCE
from h3_bends_audit import MENU, RESERVED, FILE, LABELS

PIN = "bends-study.json"


def displacement(v,model,prior,hit,z,z0):
    """Report movement on measured body rays, separate from the exact hit at a photo mark."""
    use = (hit>=0)&v.valid
    y,x = np.nonzero(use)
    delta = (z[use].astype(float)-z0[use])*1.e6
    support = np.any(model.xyz!=prior.xyz,axis=1)
    edited = support[:int((hit>=0).sum())][v.valid[hit>=0]]
    if np.any((abs(delta)>2.)&~edited):
        raise ValueError("A fixed body sample moved")
    columns = np.column_stack((np.rint(delta),1000*edited)).astype(np.int32)
    tiles = cuts.tile(cuts.Cache(cuts.HOME,False),use.shape,[0,0,*cuts.SIZE],
                      np.column_stack((x,y)),columns)
    return dict(tiles,active=int(edited.sum()),protected=int((~edited).sum()),
                movementUm=np.percentile(abs(delta),[50,95,100]).round(6).tolist())


def publish(pin, reserve, checks):
    def update(study,links,v,model,prior,hit,z,z0):
        for key in links["reserve"]:
            if (checks["methods"][key]["mesh"]!=study["balance"][key]["mesh"] or
                    checks["fans"][key]["shift"]!=study["pairs"]["fans"][key]["shift"]):
                raise ValueError("Different edge or depth comparison")
        study["refinement"] = dict(links,turns=checks["turns"],**displacement(v,model,prior,hit,z,z0))
    return registered(pin,reserve,SOURCE,"banks",LABELS,update)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    base = cuts.HERE if args.check else front.DEST
    result = publish(cuts.read(base/MENU),cuts.read(base/RESERVED),cuts.read(base/FILE))
    if args.check:
        if result!=cuts.read(base/PIN):
            raise ValueError("Different bend comparison")
    else:
        cuts.atomic(base/PIN,cuts.encode(result))
    print("Bend comparison",result["report"])
