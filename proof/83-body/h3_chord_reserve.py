"""Does the edge edit move toward an unobserved estimate of the same pixels?"""
import argparse
import tempfile

import h3_depth_reserve as reserve
from h3_depth_reserve import replay
from h3_chord_review import edge, LABELS

PIN = "chord-reserve.json"


def evaluate():
    probe = {}

    def add(study,folder,check,held):
        signal = edge.inspect(study)
        probe["crossings"] = signal.crossings
        v,mask = study.trial.view,study.contact
        fitted = replay.front.geometry(v,mask,int((v.valid&~mask).sum()))
        source,marks = replay.Surface.reload(folder/"tangent.glb")
        for key in LABELS:
            result = edge.solve(study,source,marks,signal,key)
            mesh,_ = check(key,*result)
            replay.contact.files.verify(fitted,mesh,result[2])
        return dict(rim=held&(signal.weight>0.),strong=held&(signal.weight>=.95))

    with tempfile.TemporaryDirectory(dir=replay.front.DEST) as work:
        result = reserve.compare(work,also=add)
    original = replay.read(replay.HERE/reserve.PIN)
    # Retain only new measurements. Every original result must be unchanged.
    for category in ("methods","controls"):
        table = result[category]
        probe[category] = {k:{name:r.pop(name) for name in ("rim","strong")} for k,r in table.items()}
        for name in LABELS:
            if name in table:
                probe[category][name]["surface"] = table.pop(name)
    if result!=original:
        raise ValueError("A reserved-depth control changed")
    return probe


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    measured = evaluate()
    if args.check:
        if measured!=replay.read(replay.HERE/PIN):
            raise ValueError("Reserved colour comparison changed")
    else:
        replay.atomic(replay.front.DEST/PIN,replay.encode(measured))
    for k in ("tangent",*LABELS):
        print(k,measured["methods"][k]["rim"])
