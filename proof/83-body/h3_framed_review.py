"""One signed character, one sparse pose. Replay the colour checks offline.

Only a manually inspected and pinned exposure may be published. The grey
rig is an evaluation target in this study. It was never sent to this worker.
"""
import argparse
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
from PIL import Image

from h3_source_fields import TAKES
import h3_rig_review as rig
from h3_rig_review import HOME, bank, portrait, earlier, atomic, encode, URL

def examine(job,probe,*,missing_eyes=False):
    """Match original depths of detail by pupil scale. Keep grey pose control separate."""
    signed=portrait.signed_panel()
    with Image.open(HOME/job.NAME/"image.png") as original:
        mask,areas,box=rig.foreground(original)
        if len(areas)!=3:
            raise ValueError("Check coverage on all views")
        stats,deviation=rig.check_pose(original)
        with Image.open(rig.capture.inputs()[0]) as g:
            stats["guideWidth"]=rig.anatomy(np.asarray(g)[:,:,0]<225)["centralWidth"]
        if missing_eyes:
            # Navigation to the empty sockets only. No pupil, colour or likeness score.
            return dict(box=box,signedSpan=signed["pupil"],pose=stats,anatomy=rig.anatomy(mask),
                        blue=areas,green=rig.green_panel(),pupils=None,eyesOpen=False,
                        missingEyes=True,approximate=True,**rig.rig_windows(original),
                        **rig.eyes_check(original,probe)),deviation
        eyes=earlier.pupils(original,probe)
        ruler=earlier.ruler(eyes)
        marks={k:portrait.marks(portrait.sample(original,eyes,p)) for k,p in portrait.REGIONS.items()}
        metrics=dict(box=box,signedSpan=signed["pupil"],pose=stats,anatomy=rig.anatomy(mask),
                     blue=areas,green=rig.green_panel(),pupils=eyes.tolist(),marks=marks,
                     eyesOpen=True,approximate=False,**rig.rig_windows(original),
                     **rig.eyes_check(original,ruler))
    return metrics,deviation


IMAGE="6c0151cc14d250ae8d649e253845215f760956b8b232d626ad27c0a711cecd89"
PROBE=[2823,868,302]
VERDICT="Joint drawing · reject for texture"
NOTE=("The drawing keeps the fingertips apart and leaves more room for the character’s build. "
      "Both eyes are open. Check the nose and jaw against the sheet. The face is unusually smooth "
      "and the light favours image left. Hold this front out of the sculpt.")


EXPOSURES={
    "bones":(IMAGE,PROBE,"Joint drawing",VERDICT,NOTE),
    "axis":("e8cf124582faa64f99a7f17eec9e4867e751be611ca3389343be064d0a64f59e",
            [2825,886,308],"Frontal fill","Frontal fill · reject for likeness and texture",
            "The lighting request still leaves one side of the nose dark. The irises are pale, "
            "the colouring across the cheeks and nose is missing, and traces of brows remain. "
            "Do not use this face as the next input."),
    "focus":("d150d9a18bf32cf8cd2f2fe08652ae7e771d3caddd0844852292054106367054",
             [2821,866,300],"Face crop","Face crop · reject for likeness and texture",
             "The irises are closer to the signed colour. The crop does not restore the freckles "
             "or the lifted mouth corners. The cheeks remain smooth and the light is uneven."),
    "studio":("ee5be2f4f6f0e660abc378b63be57c4d1ac0125b7c8c11fad36866d317987bb6",
              [2828,849,296],"Studio brief","Studio brief · face candidate only",
              "The new brief restores visible freckles and warmer cheeks. Their locations are "
              "unverified. Check the fine upper lashes, neutral mouth and shadow beside the nose. "
              "The opaque swim covers and waistband make this a separate coverage test."),
    "feather":("cab98380570fc4e2b96a481164346e77a50deb68ae6db98db2aec7c31c751e45",
               [2826,888,302],"Revised covers","Revised covers · check lids and edges",
               "The waist is clear and the lower cover has a soft edge. Both upper boundaries "
               "look sharp. Fine upper lashes remain. The nose still casts a side shadow and "
               "the mouth is more neutral than on the signed sheet. No individual spot is verified."),
    "flush":("c5f4ec06e9645ee2ce7b98308b6dcf0a46731c58a49c7a8354bf5b3f0f7445ee",
             [2853,879,300],"Dedicated head","Dedicated head · reject for sculpting",
             "Both eyes and the slight smile return. Her freckles are fainter than in the head input. "
             "Scalp hair, eyebrows and lashes remain. Check the blue fringe and raised waistband. "
             "The head input and wording changed together."),
}

# Keep the diagnostic panel in its original chronological position. Earlier
# URLs include the list of prior shots and must remain byte-identical.
REJECTED={
    "panel":("4c8267825204527f99747ce261be68a350b140fbba7815347af1ede360483bc3",
             [2823,870,302],"Front panel","Front panel · reject · missing eyes",
             "Both eyes and lids are absent. The marked location only frames the missing features. "
             "Three soft-edged blue covers are visible. Use this trial solely to check edge response."),
}


def pin(name):
    return Path(__file__).with_name(name+"-evidence.json")


def run(check,name="bones"):
    job=TAKES[name]
    trials={k:v for k,v in EXPOSURES.items() if k!="flush"}
    trials.update(REJECTED)
    trials["flush"]=EXPOSURES["flush"]
    image,probe,title,verdict,note=trials[name]
    r=job.check(HOME/job.NAME)
    if r["sha256"]!=image:
        raise ValueError("Check coverage and eye centres before publication")
    cache=bank.Cache(bank.BANK,False)
    for path in job.inputs():
        if cache.blob(path.read_bytes(),"png")!=r["inputs"][path.name]+".png":
            raise ValueError("Different capture input")
    metrics,deviation=examine(job,probe,missing_eyes=name in REJECTED)
    previous=bank.read(rig.PIN)["view"]
    old=portrait.record(previous)
    if old["scanFront"]["shot"]!=rig.IMAGE or old["scanFront"]["signed"]!=portrait.SIGNED:
        raise ValueError("Check comparison source")
    others=[dict(key=previous,label="Shaded guide")]
    for key,(digest,_,label,_,_) in trials.items():
        if key==name:
            break
        previous=bank.read(pin(key))["view"]
        row=portrait.record(previous)["scanFront"]
        if row["shot"]!=digest or row["signed"]!=portrait.SIGNED or row["pose"]!=job.POSE:
            raise ValueError("Different source for this control")
        others.insert(0,dict(key=previous,label=label))
    context=dict(others=others,label=title,verdict=verdict)
    label=("Signed front + " if name in ("panel","flush") else "Signed sheet + ")+title.lower()
    ident=rig.publish(r,metrics,deviation,note,job=job,label=label,context=context)
    data=dict(view=ident,photo=r["sha256"],inputs=r["inputs"],graph=r["graph"],
              seconds=r["seconds"],metrics=metrics,approved=False,lock=False)
    links=rig.views(ident,metrics["signedSpan"],metrics["ruler"][2])
    if "faceSheet" in r["study"]:
        head=bank.read(Path(__file__).parents[1]/"82-references/orla-head-sheet.json")
        if (head["photo"]!=r["study"]["faceSheet"] or head["design"]!=r["design"]
                or head["panels"]["Front"]!=r["inputs"]["head.png"]+".png"):
            raise ValueError("Check exact native head source")
        for key,region in (("head","Face"),("cheek","Cheek")):
            links[key]=URL+"&"+urlencode(dict(a=head["report"],b=ident,u="Front",v="Front",region=region))
    for key,region in (("compare","Face"),("paired","Fit"),("hand","Hand")):
        links[key]=URL+"&"+urlencode(dict(a=previous,b=ident,u="Front",v="Front",region=region))
    if check and encode(data)!=encode(bank.read(pin(name))):
        raise ValueError("Different capture evaluation")
    atomic(HOME/pin(name).name,encode(data))
    atomic(HOME/(name+"-links.json"),encode(links))
    print("Verified" if check else "Published",ident)
    print(links["face"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--take",choices={**EXPOSURES,**REJECTED},default="bones")
    group=cli.add_mutually_exclusive_group()
    group.add_argument("--preview",action="store_true")
    group.add_argument("--check",action="store_true")
    args=cli.parse_args()
    if args.preview:
        rig.preview(TAKES[args.take])
    else:
        run(args.check,args.take)
