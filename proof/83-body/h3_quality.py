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
SAMPLERS=[("Euler","fresh48_rear","baseline"),("LCM","lcm48_rear","sampler")]


def verify_path(nodes, sampler):
    """Verify connectivity as well as pinned widgets. A disconnected
    SamplerLCM or VAE must not pass by merely appearing in the graph."""
    def single(kind):
        key,=[key for key,v in nodes.items() if v["class_type"]==kind]
        return key
    routes={
        "SaveImage":{"images":"VAEDecode"},
        "VAEDecode":{"vae":"VAELoader","samples":"SamplerCustomAdvanced"},
        "SamplerCustomAdvanced":{"guider":"BasicGuider","noise":"RandomNoise","sampler":sampler,
                                 "sigmas":"BasicScheduler","latent_image":"MiniMaxH3ImageConditioning"},
        "BasicScheduler":{"model":"UNETLoader"},
        "BasicGuider":{"model":"UNETLoader","conditioning":"MiniMaxH3ImageConditioning"},
        "MiniMaxH3ImageConditioning":{"clip":"CLIPLoader","vae":"VAELoader"},
    }
    for kind,links in routes.items():
        row=nodes[single(kind)]["inputs"]
        for port,source in links.items():
            output=1 if port=="latent_image" else 0
            if row.get(port)!=[single(source),output]:
                raise ValueError(f"Unexpected {kind}.{port} connection")


def compare_workflow(path):
    """Optional one-time audit of the linked JSON. Never load custom nodes."""
    from h3 import digest, LOCK
    if digest(path)!="35457ef5f4cf4c9d87dcfc7c2983fe3fe935f6fa4a484abe617f63c37c6a6bde":
        raise ValueError("Check upstream workflow revision")
    saved=json.loads(path.read_bytes())
    nodes={v["id"]:v for v in saved["nodes"]}
    def widgets(key):
        return nodes[key]["widgets_values"]
    expected={s.split("/")[-1] for s in LOCK["files"]}
    if ({widgets(k)[0] for k in (78,2,3)}!=expected or widgets(30)!=["simple",6,1] or
            widgets(59)!=[1.1,.9,0] or widgets(121)!=[False]):
        raise ValueError("Different high-resolution baseline")
    sampler=[(a,b) for _,a,b,c,slot,*_ in saved["links"] if c==27 and slot==2]
    if sampler!=[(59,0)] or nodes[59]["type"]!="SamplerLCM":
        raise ValueError("Different sampler")
    print("Linked workflow",widgets(30),widgets(59),"seed",widgets(28),
          "edit",widgets(119),"save",widgets(86)[1])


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


def publish(samplers=False):
    from h3_publish import bank, INDEX, ROOT, prepare_frame, h3

    book=bank.read(INDEX)
    cache=bank.Cache(bank.BANK,False)
    frames={}
    if samplers and "lcm48_rear" not in book["files"]:
        return
    series=SAMPLERS if samplers else SERIES
    baseline=bank.read(ROOT/series[0][1]/"graph.json")
    for title,job,change in series:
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
    key="samplers" if samplers else "settings"
    role="h3-"+key
    data=dict(name="orla",role=role,kind="body",h3Study="Orla · settings audit",frames=frames,
              views=list(frames),inputs={"seed":"12345 / 12346","design":h3.DESIGN},stats={},
              finding="All rows share the Euler rear prompt. One variable changes from Euler per row. Check the paper first, then the back and hands.")
    if samplers:
        data.update(h3Study="Orla · Euler and LCM",inputs=dict(seed=h3.EDIT_SEED,design=h3.DESIGN),
                    finding="Only the sampler changes. Both use a fresh seed relative to the original front. Compare the wrists, scalp, pigment and skin at 1∶1.")
    ident=cache.blob(bank.encode(data),"json").split(".")[0]
    with bank.updating(bank.REVIEW/"catalog.json") as catalog:
        title="H3 · Euler vs LCM" if samplers else "H3 · Edit settings"
        catalog["orla"][role]=dict(title=title,key=ident,views=data["views"],kind="body")
    print(key,ident)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samplers",action="store_true",help="Rebuild just the LCM pair")
    from pathlib import Path
    parser.add_argument("--workflow",type=Path,help="Also check the upstream example JSON by hash")
    args=parser.parse_args()
    if args.workflow:
        compare_workflow(args.workflow)
    if not args.samplers:
        publish()
    publish(True)
