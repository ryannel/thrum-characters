"""Assemble the public HM08 rest mesh and signed guide panels. No model or fitting."""
import sys
import io
import json
import numpy as np
from PIL import Image
import h3
sys.path.insert(0, str(h3.HERE.parents[1] / "pipeline"))
sys.path.insert(0, str(h3.HERE.parent / "82-references"))
import base
import designs

ROOT = designs.BANK.parent / "body83/turn/form"
JOINTS = ("Head","Neck","Hips","LeftArm","LeftForeArm","LeftHand","LeftHandMiddle1",
          "LeftHandThumb1","LeftUpLeg","LeftLeg","LeftFoot","LeftToeBase")


def template():
    cfg = base.config("orla")
    v = base.human(cfg)
    _,_,q,_,groups = base.obj(base.T / "base.obj")
    joints, weights = base.skeleton(v)
    selected, faces = np.unique(q[groups["body"]],return_inverse=True)
    mask = lambda tokens: weights[selected][:,[i for i,k in enumerate(joints)
                 if any(t in k for t in tokens)]].sum(1).clip(0,1)
    data = dict(xyz=v[selected], faces=faces.reshape(-1,4),
                arms=mask(("Arm","Hand")), hands=mask(("Hand",)), legs=mask(("Leg","Foot","Toe")),
                head=mask(("Head",)), joints=np.array([joints[k][0] for k in JOINTS]), names=np.array(JOINTS))
    return data


def prepare(dest=ROOT):
    dest.mkdir(parents=True, exist_ok=True)
    spec, raw = designs.approved("orla")
    if spec["sha256"] != h3.DESIGN:
        raise ValueError("Check sheet")
    data = template()
    with Image.open(io.BytesIO(raw)) as im:
        # Keep the oblique and rear panels entirely out of this stage.
        for k, i in [("front",0),("side",2)]:
            data[k]=np.asarray(im.crop((round(i*im.width/4),0,round((i+1)*im.width/4),im.height)).convert("RGB"))
    np.savez_compressed(dest / "source.npz", **data)
    print("Source",h3.digest(dest/"source.npz"),data["xyz"].shape,data["faces"].shape)
    print(dict(zip(JOINTS, np.round(data["joints"],3).tolist())))
    print("Body limits",data["xyz"].min(0),data["xyz"].max(0))


if __name__ == "__main__":
    prepare()
