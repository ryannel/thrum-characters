"""Publish a named comparison of verified captures. This process cannot rent or submit."""
import argparse
import re

from h3_publish import bank, INDEX, ROOT, NAMES, h3, pin, publish
from h3_orbit import plan, check_receipt, attempt


def register(key, jobs, title, finding):
    if not re.fullmatch("orbit[A-Z][A-Za-z0-9]{0,20}", key):
        raise ValueError("Name this comparison orbit followed by a capitalised word")
    book = bank.read(INDEX)
    if key in book["published"] or key in book["groups"]:
        raise ValueError("Choose a fresh comparison name. Saved links are immutable.")
    cast = bank.read(INDEX.with_name("orla-orbit.json"))
    proposed = {r["job"]:r for r in plan(cast, book["files"])}
    confirmed = {}
    notes = {}
    for job in jobs:
        if not re.fullmatch("[a-z][a-z0-9_]{0,40}",job):
            raise ValueError("Invalid job")
        r = bank.read(ROOT/job/"receipt.json")
        if job in proposed:
            check_receipt(proposed[job],r)
        elif job.startswith("shot_"):
            check_receipt(attempt(cast,job),r)
        elif job == cast["profile"]["job"]:
            if cast["profile"]["sha256"] != r["sha256"] or r["study"]["view"] != "right":
                raise ValueError("Wrong saved profile")
        elif job not in book["files"]:
            raise ValueError("Plan the attempt first")
        if not (ROOT/job/"fields.json").exists():
            raise ValueError("Missing predicted fields for "+job)
        label = NAMES[r["study"]["view"]]
        if label in confirmed:
            raise ValueError("One photograph per camera")
        confirmed[label] = job
        if job == cast["rear"]["job"]:
            notes[job] = book["groups"]["singleFields"]["notes"][job]
    if not {"Right", "Front"} <= set(confirmed):
        raise ValueError("Both reference axes are required to estimate angles")
    book = pin(jobs)
    book["groups"][key] = dict(jobs=jobs,title="Orla · "+title,finding=finding,valid=True,
                               calibrate=True,poseAnchor="Right",profiles=True,bilateral=True,arcs=True,
                               rangeAxes=True,outline="violet",notes=notes)
    published = publish(book,[key])["h3-"+key]["key"]
    latest = bank.read(INDEX)
    if key in latest["published"] or any(book["files"][j]!=latest["files"][j] for j in jobs):
        raise ValueError("Check concurrent changes before registering "+key)
    latest["groups"][key] = book["groups"][key]
    latest["published"][key] = published
    h3.write(INDEX,latest)
    for name,row in bank.read(bank.REVIEW/(published+".json"))["frames"].items():
        print(name,row["camera"],row.get("edge"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key")
    cli.add_argument("jobs",nargs="+")
    cli.add_argument("--title",required=True)
    cli.add_argument("--finding",required=True)
    args = cli.parse_args()
    register(args.key,args.jobs,args.title,args.finding)
