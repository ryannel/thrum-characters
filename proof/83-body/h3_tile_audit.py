"""Cross-check the private measurements, then describe their origin and totals."""
import argparse
import json

from h3_tile_job import plan, verify, HERE, DEST, sha, TASKS, read

PIN = "photo-observations.json"


def audit():
    spec = plan()
    outputs = {}
    seen = {}
    for task in TASKS:
        record = verify(DEST/task,spec,task)
        entries = record["items"]
        for key,row in entries.items():
            if row["flipped"]:
                continue
            if row["input"]!=seen.setdefault(key,row["input"]):
                raise ValueError("Predictors used different RGB tensors")
        outputs[task] = dict(count=sum(len(r["raw"]) for r in entries.values()),
            receipt=sha(DEST/task/"measurements.json"),seconds=round(sum(r["seconds"] for r in entries.values()),5),
            predictions=len(entries),model=spec["models"][task]["repo"],revision=spec["models"][task]["revision"])
    if (set(seen)!=set(spec["windows"]) or spec["retries"]!=0 or
            [outputs[q]["count"] for q in TASKS]!=[50,192]):
        raise ValueError("Check original batch")
    return dict(schema=1,image=spec["image"],fields=spec["fields"],workers=spec["code"],
                commonInputs=len(seen),reserved=sorted(k for k,r in spec["windows"].items() if r["reserve"]),
                runs=outputs)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    evidence = audit()
    if args.check:
        if evidence!=read(HERE/PIN):
            raise ValueError("Restore the saved measurements and model versions")
    else:
        (DEST/PIN).write_text(json.dumps(evidence,sort_keys=True,indent=2)+"\n")
    print("Paired RGB windows",evidence["commonInputs"])
