"""Camera screen on the same stock proxy. The saved views test visibility only."""
from itertools import product

import numpy as np

from h3_pose_study import ANGLES, POSES, VIEWS, body, scene, visibility
from h3_pose_review import OUT
from sculpt.store import atomic, encode

RING=list(VIEWS.values())[:8]
REGIONS=["Left","Right","Left tips","Right tips","chin","crown","soles","flanks","underarm"]


def families():
    cases={"Original":list(VIEWS.values()),"Expanded":[*VIEWS.values(),(45,-45),(-45,-45)]}
    cardinal=RING[::2]
    near=[RING[1],RING[-1]]
    far=[RING[3],RING[5]]
    for l,h,y in product([35,45,55],[35,45,55],[25,45,60]):
        low=[(y,-l),(-y,-l)]
        high=[(135,h),(-135,h)]
        suffix=f"-{l}-{h}-{y}"
        for label,r in [("four",cardinal),("back",cardinal+far),
                        ("front",cardinal+near),("all",RING)]:
            cases[label+suffix]=r+low+high
        cases["split"+suffix]=RING+[low[0],high[1]]
        cases["top"+suffix]=RING+low+[(180,h)]
        cases["three"+suffix]=cardinal+near+low+[(180,h)]
    return cases


def screen(pose,cases,incidence=60):
    angles=list(dict.fromkeys(q for xx in cases.values() for q in xx))
    summary,_=visibility(body(*POSES[pose])[0],dict(zip(angles,angles)),np.cos(np.deg2rad(incidence)))
    return {name:summary(coordinates) for name,coordinates in cases.items()}


def shifted(cases):
    """Apply a modest common yaw and elevation error to the inclined shots."""
    out={}
    for name,cameras in cases.items():
        for yaw,tilt in product([-6,0,6],repeat=2):
            suffix=f" {yaw} {tilt}"
            out[name+suffix]=[(x+yaw,y+tilt) if y else (x,y) for x,y in cameras]
    return out


def bounds(results,names):
    out={}
    for name in names:
        rows=[r for k,r in results.items() if k.split(" ")[0]==name]
        out[name]={k:np.min([row[k] for row in rows],axis=0).tolist() for k in REGIONS}
    return out


def framing():
    """Best possible linear gain at constant pixel area, ignoring model limits."""
    xyz,_=body(*POSES["open"])
    result={}
    for name,angle in ANGLES.items():
        cam,q,w,h=scene(xyz,angle,5632)
        dx,dy=np.ptp(q,axis=0)[:2]
        result[name]=dict(span=[round(dx),round(dy)],aspect=round(float(dx/dy*.925/.92),3),
                          gain=round(float(np.sqrt(w*h*.92*.925/(dx*dy))-1),4))
    return result


def run():
    trials=families()
    reference=screen("open",trials)
    chosen=["Original","Expanded","front-55-55-45","back-55-55-45","top-55-55-25",
            "all-55-55-25","all-55-55-45","all-45-45-45","all-35-35-45"]
    check={name:trials[name] for name in chosen}
    results=dict(cameras=trials,usable=reference,framing=framing(),
                 shifted=bounds(screen("open",shifted(check)),check),
                 strict=screen("open",check,50),stock=screen("stock",check))
    atomic(OUT/"pose-cameras.json",encode(results))
    for k in ("usable","shifted","strict","stock"):
        print(k)
        for name in chosen:
            r=results[k][name]
            print(name,*(f"{r[key][0]:.1f}/{r[key][1]:.1f}" for key in REGIONS),flush=True)


if __name__=="__main__":
    run()
