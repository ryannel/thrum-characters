"""One restrained wording comparison against the archived full-body front."""
import argparse
import importlib.util
import json
from pathlib import Path

import h3_realism as first
from h3_realism import SOURCE, HOME, REMOTE, GUIDES

NAME="subtle48"
ORIGINAL_WORKER="dbda551318514339776ad17ae7a3d51f140b47072dc451fd45b43d8b5af9c609"
GRAPH="1de4fecf3ccb3c8f1ad9f7192e09f69853aff2ae4bebbd500a5f4ac9fe3ce229"
PROMPT=(
    first.PROMPT.split("Change only")[0]
    +"Change only the fine surface texture. Preserve the same light and exposure. "
    "She looks 26 as in <Picture 2>, with a relaxed forehead, soft lower lids and the same "
    "faint freckles in their original positions and tones. On close inspection the skin "
    "shows subtle variations of colour and very fine, irregular pores beside the nose and "
    "on the inner cheeks. Equally fine texture is visible on the neck and hands. "
    +"The entire figure"+first.PROMPT.split("The entire figure")[1]
)


def worker():
    """Load an isolated copy of the exact protocol so both receipts can coexist."""
    path=first.h3.HERE/"h3_realism.py"
    if first.h3.digest(path)!=ORIGINAL_WORKER:
        raise ValueError("Restore the first worker")
    spec=importlib.util.spec_from_file_location("orla_subtle",path)
    job=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    job.NAME=NAME
    job.PROMPT=PROMPT
    job.GRAPH=GRAPH
    return job


def plan():
    result=worker().plan()
    result["files"]["h3_realism_subtle.py"]=first.h3.digest(Path(__file__))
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
