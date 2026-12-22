"""Evaluate the stock HM08 rig before committing to a camera or a generation.

All rays use the standard unshaped body. Nothing from this study is a
measurement of Orla. Only a grey guide can condition a new photograph.
"""
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from h3_rig import Camera, VIEWS, base, deform, frame, interp, orbit, raster, transforms
from depth.rays import face_geometry

SIDES=("Left","Right")
DIGITS=("Thumb","Index","Middle","Ring","Pinky")
EXTRA={"lowLeft":(45,-55),"lowRight":(-45,-55),"topLeft":(135,55),"topRight":(-135,55)}
ANGLES={**VIEWS,**EXTRA}
POSES={"stock":("stock",),"straight":("low",),"open":("open",0,0,55,12),
       "raised":("raised",10,4,55,12),"wide":("T",50.4,-46.9,0,12)}
BANDS={"trunk":(.22,.55),"upper":(.22,.335),"waist":(.335,.435),"hip":(.435,.55)}


@lru_cache(maxsize=1)
def source():
    v,_,q,_,g=base.obj(base.T/"base.obj")
    j,w=base.skeleton(v)
    i,t=np.unique(q[g["body"]],return_inverse=True)
    t=base.triangles(t.reshape(-1,4))
    weights=w[i]
    def group(prefixes):
        use=[n for n,b in enumerate(j) if b.startswith(prefixes)]
        return (weights[:,use].sum(axis=1)/weights.sum(axis=1))[t].mean(axis=1)>.5
    parts={"arm":group(tuple(s+b for s in SIDES for b in ("Arm","ForeArm","Hand")))}
    for side in SIDES:
        parts[side]=group(side+"Hand")
        for digit in DIGITS:
            k=side+"Hand"+digit
            parts[k]=group((k+"2",k+"3"))
    c=v[i][t].mean(axis=1)
    n,_=face_geometry(v[i],t)
    parts["chin"]=((np.abs(c[:,0])<.52)&(c[:,1]>6.05)&(c[:,1]<6.45)&
                   (c[:,2]>.75)&(n[:,1]<-.42))
    return v[i],t,j,weights,parts


def rotate(axis,degrees):
    return Rotation.from_rotvec(base.unit(axis)*np.deg2rad(degrees)).as_matrix()


def joints(name,raise_by=0.,bend=0.,twist=0.,fan=0.):
    """Preserve stock geometry and flexion except for the indicated rotations.

    Raising rotates the whole arm in the coronal plane. Additional elbow
    flexion follows the hinge implied by the rest pose. Forearm rotation
    distributes elbow to wrist. Fanning moves each intact finger about MCP.
    """
    _,_,j,_,_=source()
    if name=="low":
        return transforms(j)
    p={k:(np.eye(3),np.zeros(3)) for k in j}
    for side,sign in zip(SIDES,(1,-1)):
        def point(k):
            return j[side+k][0]
        u,e,b=point("Arm"),point("ForeArm"),point("Hand")
        arm=rotate(np.array([0.,0.,1.]),sign*raise_by)
        p[side+"Arm"]=(arm,u-arm@u)
        lower=arm@rotate(np.cross(e-u,b-e),bend)
        elbow=u+arm@(e-u)
        p[side+"Elbow"]=(lower,elbow-lower@e)
        wrist=elbow+lower@(b-e)
        turn=lower@rotate(b-e,sign*twist)
        p[side+"ForeArm"]=p[side+"Hand"]=(turn,wrist-turn@b)
        axis=frame(point("HandMiddle1")-b,point("HandIndex1")-point("HandPinky1"))[:,2]
        for finger,amount in zip(DIGITS,(.65,1.,.35,-.3,-1.)):
            k=side+"Hand"+finger
            joint=j[k+"1"][0]
            m=turn@rotate(axis,amount*fan)
            for i in ("1","2","3"):
                p[k+i]=(m,wrist+turn@(joint-b)-m@joint)
    return p


def body(*args):
    v,t,j,weights,parts=source()
    p=joints(*args)
    xyz=v if args==("stock",) else deform(v,j,weights,p)
    tips=[]
    for side in SIDES:
        row=[]
        for digit in DIGITS:
            key=side+"Hand"+digit+"3"
            a,b,_=j[key]
            r,d=p[key]
            row.append(r@((a+b)*.5)+d)
        tips.append(row)
    return xyz,np.asarray(tips)


def scene(xyz,view,w=682):
    h=w*3//2
    r=orbit(*view)
    v=xyz@r.T
    scale=min(.925*h/np.ptp(v[:,1]),.92*w/np.ptp(v[:,0]))
    mid=(v.min(0)+v.max(0))/2
    cam=Camera(r,scale,[w/2-mid[0]*scale,h/2+mid[1]*scale,0.])
    return cam,cam.project(xyz),w,h


def obstruction(q,hit):
    """Count only where an arm is nearer than the very same ray without arms."""
    v,t,_,_,parts=source()
    isarm=parts["arm"]
    h,w=hit.shape
    torso,bar,_=raster(q,t[~isarm],w,h)
    blocked=(hit>=0)&isarm[hit]&(torso>=0)
    y,x=np.nonzero(torso>=0)
    vals=interp(v,t[~isarm],torso[y,x],bar[y,x])
    level=(v[:,1].max()-vals[:,1])/np.ptp(v[:,1])
    ratios={}
    for name,(lo,hi) in BANDS.items():
        keep=(level>=lo)&(level<hi)
        ratios[name]=round(100.*float(blocked[y[keep],x[keep]].mean()),2)
    return ratios,blocked


def gaps(cam,tips,hit):
    """Conservative distal gap check. Require both visible tips and background.

    Each chord runs between projected last-bone midpoints. Count the longest
    uninterrupted run of background along it at a quarter-pixel step.
    """
    parts=source()[-1]
    result={}
    for side,hand in zip(SIDES,tips):
        end=cam.project(hand)[:,:2]
        seen=[]
        for digit,(x,y) in zip(DIGITS,np.rint(end).astype(int)):
            i=hit[y-1:y+2,x-1:x+2]
            seen.append(((i>=0)&parts[side+"Hand"+digit][i]).any())
        row=[]
        for n,(a,b) in enumerate(zip(end,end[1:])):
            size=np.linalg.norm(b-a)
            count=int(np.ceil(size*4))+1
            x,y=np.rint(np.linspace(a,b,count)).astype(int).T
            runs=np.diff(np.r_[False,hit[y,x]<0,False].astype(int))
            run=(np.where(runs<0)[0]-np.where(runs>0)[0]).max(initial=0)
            extent=run*size/max(1,count-1)
            row.append(round(float(extent),1) if seen[n] and seen[n+1] else 0.)
        result[side]=row
    return result


def view(body,angle,w=682):
    xyz,tips=body
    c,q,w,h=scene(xyz,angle,w)
    hit,b,_=raster(q,source()[1],w,h)
    ratios,blocked=obstruction(q,hit)
    data=dict(blocked=ratios,figure=round(np.ptp(xyz[:,1])*c.scale),gaps=gaps(c,tips,hit))
    return data,hit,b,blocked,q


def visible_centres(xyz,t,eye,keep,cosine=.5):
    """Test occlusion at triangle centres without quantising to a pixel grid.

    The projected triangle must lie in the disc about its centroid through
    the furthest vertex. Group by radius to bound candidate lists.
    """
    p=xyz@eye.T
    normal,_=face_geometry(p,t)
    visible=(normal[:,2]>=cosine)&keep
    a,b,c=p[t].transpose(1,0,2)
    mid=(a+b+c)/3
    radius=np.sqrt(np.max(np.sum((p[t,:2]-mid[:,None,:2])**2,axis=2),axis=1))
    ids=np.flatnonzero(visible)
    if not len(ids):
        return visible
    tree=cKDTree(mid[ids,:2])
    bucket=np.frexp(radius)[1]
    lo=np.min(mid[ids,:2],axis=0)
    hi=np.max(mid[ids,:2],axis=0)
    nearby=((mid[:,:2]>=lo-radius[:,None])&(mid[:,:2]<=hi+radius[:,None])).all(1)
    for k in np.unique(bucket[nearby]):
        idx=np.where((bucket==k)&nearby)[0]
        hits=cKDTree(mid[idx,:2]).sparse_distance_matrix(tree,2.**k,output_type="coo_matrix")
        i,j=idx[hits.row],ids[hits.col]
        valid=(i!=j)&(radius[i]>=hits.data)
        i,j=i[valid],j[valid]
        u,v,w=b[i]-a[i],c[i]-a[i],mid[j]-a[i]
        def cross(x,y):
            return x[:,0]*y[:,1]-x[:,1]*y[:,0]
        det=cross(u,v)
        ok=np.abs(det)>1.e-12
        z=np.where(ok,det,1.)
        s,r=cross(w,v)/z,cross(u,w)/z
        nearer=s*u[:,2]+r*v[:,2]>w[:,2]+1.e-7
        visible[j[ok&(s>=0)&(r>=0)&(s+r<=1)&nearer]]=False
    return visible


def regions():
    v,t,_,_,parts=source()
    centre=v[t].mean(axis=1)
    level=(v[:,1].max()-centre[:,1])/np.ptp(v[:,1])
    out={k:parts[k] for k in (*SIDES,"chin")}
    out["crown"]=(level<.04)&(face_geometry(v,t)[0][:,1]>.6)
    out["soles"]=(level>.96)&(face_geometry(v,t)[0][:,1]<-.6)
    for side in SIDES:
        out[side+" tips"]=np.logical_or.reduce([parts[side+"Hand"+d] for d in DIGITS])
    out["flanks"]=(level>=.22)&(level<.55)&~parts["arm"]&(abs(face_geometry(v,t)[0][:,0])>.65)
    out["underarm"]=(level>.215)&(level<.29)&(abs(centre[:,0])>1.3)&(abs(centre[:,0])<2.8)
    return out


def visibility(xyz,angles=ANGLES,cosine=.5,*,whole=False):
    v,t,_,_,_=source()
    _,weight=face_geometry(v,t)
    sets=regions()
    keep=np.logical_or.reduce(list(sets.values()))
    if whole:
        keep[:]=True
    seen={k:visible_centres(xyz,t,orbit(*a),keep,cosine) for k,a in angles.items()}
    def summary(names):
        hits=np.sum([seen[k] for k in names],axis=0)
        return {k:[round(100.*float(np.sum(weight[mask&(hits>=n)])/weight[mask].sum()),2) for n in (1,2)]
                for k,mask in sets.items()}
    return summary,seen
