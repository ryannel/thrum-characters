"""Prepare and verify prompt-only edits on the same three signed inputs."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

from h3_focus import Focus
from h3_framed import h3, HOME, read, graph_hash

DRAFT = h3.HERE/"h3_studio.py"


def text(path):
    if path.suffix==".txt":
        prompt=path.read_text().removesuffix("\n")
    else:
        body=ast.parse(path.read_bytes()).body
        values=[node.value for node in body if isinstance(node,ast.Assign)
                and any(isinstance(k,ast.Name) and k.id=="STUDIO" for k in node.targets)]
        if len(values)!=1 or not isinstance(values[0],ast.Constant):
            raise ValueError("Provide one STUDIO string literal")
        prompt=values[0].value
    if not isinstance(prompt,str) or not prompt.strip() or "\n" in prompt:
        raise ValueError("Provide the complete paragraph")
    return prompt


def preview(path, key):
    from h3_studio_sent import TAKES
    if not re.fullmatch("[a-z]{3,24}",key):
        raise ValueError("Use lowercase letters for the new study name")
    control=TAKES["studio"]
    graph=read(HOME/control.NAME/"graph.json")
    if graph_hash(graph)!=control.GRAPH:
        raise ValueError("Use the original studio capture")
    prompt=text(path)
    graph["MiniMaxH3ImageConditioning.0"]["inputs"]["prompt"]=prompt
    graph["SaveImage.0"]["inputs"]["filename_prefix"]=key+"48"
    return dict(name=key+"48",graph=graph_hash(graph),prompt=prompt,
                textHash=hashlib.sha256(prompt.encode()).hexdigest())


def frozen(path):
    spec=read(path)
    if (path.name!="orla-"+spec["name"][:-2]+".json" or
            not re.fullmatch("[a-z]{3,24}48",spec["name"]) or
            hashlib.sha256(spec["prompt"].encode()).hexdigest()!=spec["textHash"]):
        raise ValueError("Check submitted copy")
    return Focus(spec["name"],spec["graph"],spec["prompt"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key")
    cli.add_argument("--draft",type=Path,default=DRAFT)
    action=cli.add_mutually_exclusive_group()
    action.add_argument("--freeze",action="store_true",help="Save an immutable new file locally")
    action.add_argument("--check",action="store_true")
    action.add_argument("--render",action="store_true")
    args=cli.parse_args()
    if not re.fullmatch("[a-z]{3,24}",args.key):
        cli.error("Use a short name")
    record=h3.HERE/("orla-"+args.key+".json")
    if args.render or args.check:
        job=frozen(record)
        if args.render:
            job.submit()
        else:
            print("Verified",job.check(HOME/job.NAME)["sha256"])
    else:
        data=preview(args.draft,args.key)
        print(data["prompt"])
        print("Offline preview. No render. SHA-256",data["textHash"])
        if args.freeze:
            with record.open("x") as f:
                json.dump(data,f,indent=2,ensure_ascii=False)
                f.write("\n")
