"""Single sentence deletion test. Preserve both preceding workers exactly."""
import argparse
import json
from pathlib import Path

import h3_realism_subtle as restrained
from h3_realism import SOURCE, HOME, REMOTE, GUIDES, h3

NAME="plain48"
PRIOR_WORKER="7a46a77a70be165534201417cae7430944a42d63c6665fcaad558782fcc501c0"
GRAPH="d1d408c463be3d2eead36f4668baf677cc3df626c5606891b3c790859b682263"
DELETE="Equally fine texture is visible on the neck and hands. "
PROMPT=restrained.PROMPT.replace(DELETE,"",1)


def worker():
    if h3.digest(h3.HERE/"h3_realism_subtle.py")!=PRIOR_WORKER or restrained.PROMPT.count(DELETE)!=1:
        raise ValueError("Restore the restrained wording control")
    job=restrained.worker()
    job.NAME=NAME
    job.PROMPT=PROMPT
    job.GRAPH=GRAPH
    return job


def plan():
    result=worker().plan()
    result["files"]["h3_realism_subtle.py"]=PRIOR_WORKER
    result["files"]["h3_realism_plain.py"]=h3.digest(Path(__file__))
    return result


def check(folder):
    return worker().check(folder)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    action=cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan",action="store_true")
    action.add_argument("--render",action="store_true")
    action.add_argument("--check",action="store_true")
    args=cli.parse_args()
    if args.render:
        worker().submit()
    elif args.plan:
        print(json.dumps(plan(),indent=2))
    else:
        print("Verified",NAME,check(HOME/NAME)["sha256"])
