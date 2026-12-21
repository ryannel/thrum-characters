"""Audit one-variable H3 edits and measure the static background in the shared viewer."""
import argparse
import copy
import json

import cv2
import numpy as np
from PIL import Image

# Patches selected above the shoulders on either side of the head. All
# comparisons use 1600 px across the full shot. Never resize the review image.
WINDOWS=((.115,.06,.265,.192),(.735,.06,.885,.192))
SERIES=[
    ("Euler","clean48_rear","baseline"),
    ("Texture","spin48_rear","sampler"),
    ("Trim","trim48_rear","input"),
    ("16 MP","clean16_rear","canvas"),
    ("New seed","fresh48_rear","seed")
]


def signal(image):
    small=np.asarray(image.convert("RGB").resize((1600,2400),Image.Resampling.LANCZOS))
    gray=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY).astype("f")
    residual=gray-cv2.GaussianBlur(gray,(0,0),5)
    chips=[]
    for rect in WINDOWS:
        x,y,r,b=np.rint(np.multiply(rect,[1600,2400]*2)).astype(int)
        area=small[y:b,x:r]
        if np.percentile(area,5)<155 or np.percentile(np.ptp(area,axis=2),95)>36:
            raise ValueError("Confirm that probe windows are clear background")
        chips.append(residual[y:b,x:r].ravel())
    return np.concatenate(chips).astype(float)


def compare(first,second):
    """Compare the actual submitted graphs, ignoring generated node IDs and output name."""
    def decode(graph):
        # The saved audit graphs have one instance of each node type and one input.
        def visit(ident):
            row=graph[ident]
            result={"type":row["class_type"]}
            for k,v in row["inputs"].items():
                if isinstance(v,list):
                    result[k]=(visit(v[0]),v[1])
                elif k!="filename_prefix":
                    result[k]=v
            return result
        root,=[n for n in graph if graph[n]["class_type"]=="SaveImage"]
        return visit(root)
    def strip(tree):
        tree=copy.deepcopy(tree)
        vals=tree["images"][0]["samples"][0]
        if vals["guider"][0]["conditioning"][0]!=vals["latent_image"][0]:
            raise ValueError("Mismatched latent")
        def strip_condition(c):
            return (c.pop("width"),c.pop("height")),c.pop("images.image_1")
        size,guide=strip_condition(vals["latent_image"][0])
        strip_condition(vals["guider"][0]["conditioning"][0])
        return dict(canvas=size,input=guide,sampler=vals.pop("sampler"),
                    seed=vals["noise"][0].pop("noise_seed"),other=tree)
    a,b=map(lambda g:strip(decode(g)),(first,second))
    return [k for k in a if a[k]!=b[k]]


def publish():
    from h3_publish import bank, INDEX, ROOT, prepare_frame, h3

    book=bank.read(INDEX)
    cache=bank.Cache(bank.BANK,False)
    frames={}
    baseline=bank.read(ROOT/SERIES[0][1]/"graph.json")
    for title,job,change in SERIES:
        # The settings comparison was published before all four jobs had
        # maps. Keep the same RGB-only evidence even when maps arrive.
        original=book["files"][job]
        if job!="spin48_rear":
            original={k:v for k,v in original.items() if not k.startswith("fields.")}
        f=prepare_frame(cache,job,original,book)
        spec=f["study"]
        if spec["view"]!="rear" or spec["source"]!="direct" or spec["angle"]!=[180,0]:
            raise ValueError("Check rear camera")
        diff=compare(baseline,bank.read(ROOT/job/"graph.json"))
        if diff!=([] if change=="baseline" else [change]):
            raise ValueError("Confounded graph comparison "+job+" "+str(diff))
        with Image.open(ROOT/job/"image.png") as original:
            sample=signal(original)
            if not frames:
                first=sample
        correlation=float(np.corrcoef(first,sample)[0,1]) if sample.std()>0 and first.std()>0 else 0.
        f["quality"]=dict(change=change,seed=h3.job_seed(spec),windows=WINDOWS,
                          rms=round(float(np.sqrt(np.mean(sample**2))),3),
                          tail=round(float(np.percentile(abs(sample),95)),3),
                          repeat=round(correlation,3))
        print(title,f["seconds"],json.dumps(f["quality"]))
        frames[title]=f
    role="h3-settings"
    data=dict(name="orla",role=role,kind="body",h3Study="Orla · settings audit",frames=frames,
              views=list(frames),inputs={"seed":"12345 / 12346","design":h3.DESIGN},stats={},
              finding="All rows share the Euler rear prompt. One variable changes from Euler per row. Check the paper first, then the back and hands.")
    ident=cache.blob(bank.encode(data),"json").split(".")[0]
    with bank.updating(bank.REVIEW/"catalog.json") as catalog:
        catalog["orla"][role]=dict(title="H3 · Edit settings",key=ident,views=data["views"],kind="body")
    print("settings",ident)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    publish()
