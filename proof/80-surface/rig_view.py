"""Display the actual head cut from an exported MakeHuman rig."""
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from banana import sha
from clay.fit import validate_motion
from clay.verify import Rig
from clay.registration import NECK_CUT
from depth.shell.clip import crop
from depth.shell.surface import normals
from run_pair import CACHE,read,save
from publish_step import WEB
from third import lens
from locked import unpack
from checkpoint import export


def rig_surface(s,folder):
    report=read(folder/'report.json')
    path=folder/'clay.glb'
    if (sha(path)!=report['sha256'] or sha(folder/'cage.npz')!=report['cage']
            or report["inputs"]["sheet"]!=s.raw["inputs"]["sheet"]
            or report["calibration"]!=sha(s.cal/'cameras.json')):
        raise ValueError("Stale export or capture")
    validate_motion(report["rig"])
    rig=Rig(path)
    v,t=rig.parts["Skin"]
    u,f=rig.parts["Eyes"]
    y=NECK_CUT*report["spanMm"]
    v,t=crop(v,t,1,y)
    return report,np.vstack([v,u]),np.vstack([t,f+len(v)])


def card_for(s,folder):
    report,v,t=rig_surface(s,folder)
    cameras=report["cameras"]
    front=lens(cameras["front"])
    n=normals(v,t)
    code=np.uint8(np.clip(np.rint(n@front.R.T*[-127.5,127.5,127.5]+127.5),0,255))
    card=export((front.project(v),t,code))
    q,faces,rgb=unpack(card)
    err=float(np.abs(front.unproject(q)-v).max())
    if (err>1.e-5*s.fixture.span or not np.array_equal(faces,t)
            or not np.array_equal(rgb,code)):
        raise ValueError("Preview data changed")
    card.update(title="MakeHuman clay",description="Rigged clay from the ten cameras. Normals come from the exported geometry.",
        sheet=report["inputs"]["sheet"],stage=len(cameras),used=list(cameras),
        cameras=cameras,glb=report["sha256"],drift=err,rigged=True,trianglesOnly=True)
    print("Workbench",card["key"],"drift",err,flush=True)
    return card


def preview(s,card):
    doc=read(WEB/"steps.json")
    if doc["sheet"]!=card["sheet"] or doc["sheet"]!=s.raw["inputs"]["sheet"]:
        raise ValueError("Check capture selection")
    doc.update(steps=[card],current="MakeHuman clay · In review",active=False,
               updated=datetime.now(timezone.utc).isoformat())
    dest=WEB/"work-steps.json"
    tmp=dest.with_suffix(".tmp")
    save(tmp,doc)
    tmp.replace(dest)

