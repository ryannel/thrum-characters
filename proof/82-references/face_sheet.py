"""A dedicated face sheet from the same portrait as a signed four-view design.

The signed asset stays unchanged. Never promote a generated face to an input
through this command. Plans and saved reviews run without an API key.
"""
import argparse
import json
import os
from pathlib import Path

import character_sheet as sheet
import capture
from designs import approved

HERE=Path(__file__).resolve().parent
LAYOUT="""Exactly four head-and-shoulders portraits in one horizontal row of four
equal cells. Left to right, direct front, front three-quarter turned 45 degrees
toward image left, exact profile facing image left, direct back. Rotate the same
person including shoulders. Her gaze follows her nose. Keep expression,
facial features, hair, colouring and clothing consistent at every angle.
Level camera at eye height, long lens with minimal perspective. Identical scale,
aligned crowns and chins. Fill each panel with the full head, neck and tops of the
shoulders. Keep the whole hair silhouette inside each cell with a small margin.
Soft diffuse neutral studio light on a seamless light grey background. Crisp
natural photographic detail. No labels, borders, extra figures or text."""


def prepare(brief_path,attempt):
    brief=json.loads(brief_path.read_bytes())
    name=brief["subject"]
    asset,_=approved(name)
    if name not in capture.DEV or asset.get("layout")!="four-view" or not brief.get("face_reference"):
        raise ValueError("Choose a signed design created from its original portrait")
    base=capture.BANK/asset["path"]
    original,image=sheet.prepare(brief,base.parent.name)
    recorded=json.loads(base.with_name("submission.json").read_bytes())
    if recorded!=original or original["input"]!=capture.digest(image):
        raise ValueError("This portrait, identity or seed did not generate the signed design")
    sheet.plan(brief,attempt)  # same development subject and attempt checks
    prompt="\n\n".join(("Photorealistic character design sheet of one fictional adult for 3D modelling.",
                         "Dedicated facial reference for the same adult character.",
                         brief["identity"].strip(),brief["wardrobe"].split(". ")[0]+".",LAYOUT))
    data=sheet.request(name,attempt,prompt,original["input"])
    data.update(role="face-sheet",sourceKind="portrait",signed=asset["sha256"])
    if (data["seed"]!=original["seed"] or data["model"]!=original["model"] or
            data["thinking"]!=original["thinking"] or
            dict(data["config"],image_size=original["config"]["image_size"])!=original["config"]):
        raise ValueError("Unexpected change from signed turnaround")
    return data,image


def submit(folder,data,image,pin):
    if os.getenv("THRUM_OFFLINE"):
        raise RuntimeError("Offline")
    if (pin!=capture.digest(json.dumps(data,sort_keys=True).encode()) or
            capture.digest(image)!=data["input"] or folder.exists()):
        raise ValueError("Changed or previously attempted request")
    fence=capture.BANK/"limit-to"
    before=fence.read_bytes() if fence.exists() else None
    name=data["subject"].encode()
    if before is not None and before.strip() not in (b"paused",name):
        raise ValueError("Another cast session is active")
    fence.write_bytes(name)
    try:
        capture.send(folder,data,image)
    finally:
        if fence.is_file() and fence.read_bytes()==name:
            if before is None:
                fence.unlink()
            else:
                fence.write_bytes(before)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("brief",type=Path)
    cli.add_argument("--attempt",default="portrait")
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--submit",metavar="PIN")
    mode.add_argument("--review",action="store_true")
    mode.add_argument("--check",action="store_true",help="Rebuild and verify against the saved proposal offline")
    args=cli.parse_args()
    data,image=prepare(args.brief,args.attempt)
    folder=capture.BANK/"inputs"/data["subject"]/data["role"]/args.attempt
    if args.review or args.check:
        from face_sheet_review import review
        expected=HERE/(data["subject"]+"-head-sheet.json")
        observed=review(folder,data,image)
        if args.check and json.loads(expected.read_bytes())!=observed:
            raise ValueError("Different head proposal, portrait, design or receipt")
    elif args.submit:
        submit(folder,data,image,args.submit)
    else:
        pin=capture.digest(json.dumps(data,sort_keys=True).encode())
        print(json.dumps(dict(data,exists=folder.exists(),pin=pin),indent=2))


if __name__=="__main__":
    main()
