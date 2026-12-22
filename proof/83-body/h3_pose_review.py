"""Publish immutable orthographic comparisons to the shared references viewer."""
from urllib.parse import urlencode

import numpy as np
from PIL import Image

import h3_pose_study as study
from h3_rig import Surface, base, interp, orbit
from h3_publish import bank, URL
from sculpt.store import atomic


def layers(body,angle,w=1024,coverage=None):
    xyz,_=body
    v,t,_,_,parts=study.source()
    _,hit,b,blocked,q=study.view(body,angle,w)
    mesh=Surface(xyz,t,np.ones(len(xyz)))
    y,x=np.nonzero(hit>=0)
    tri=hit[y,x]
    axes=base.unit(interp(mesh.axes(),t,tri,b[y,x]))
    light=145+axes@(np.array([-.24,.38,.77])@orbit(*angle))*64
    level=(v[:,1].max()-interp(v,t,tri,b[y,x])[:,1])/np.ptp(v[:,1])
    shade=183+(light-183)*base.ramp(.142,.158,level)
    grey=np.full((*hit.shape,3),245,np.uint8)
    grey[y,x]=np.rint(shade[:,None]).astype(np.uint8)
    color=grey.copy()
    arm=parts["arm"][tri]
    shade=np.clip(light/193,.47,1.14)[:,None]
    color[y[arm],x[arm]]=np.rint(shade[arm]*[42,153,155]).astype(np.uint8)
    overlap=blocked[y,x]
    color[y[overlap],x[overlap]]=np.rint(shade[overlap]*[223,130,38]).astype(np.uint8)
    if coverage is not None:
        # Inspect the underlying rig here. Only the plain grey guide with
        # its blank face is eligible for the separate capture operation.
        palette=np.array([[219,63,118],[224,144,36],[61,160,148]])
        for key,count in coverage.items():
            canvas=grey.copy()
            canvas[y,x]=np.rint(shade*palette[np.minimum(2,count[tri])]).astype(np.uint8)
            coverage[key]=canvas
    return color,grey,[int(x.min()),int(y.min()),int(np.ptp(x)+1),int(np.ptp(y)+1)]


POSES={
    "stock":("Stock A","Unmodified HM08. Both elbows bend about 47° forward."),
    "straight":("Straight arms","Fingers face the front camera. The straighter forearms cross the waist and hips in profile."),
    "open":("Open hands","Stock shoulder, elbow and wrist positions. Turn each forearm 55° and spread fingers up to 12°."),
    "raised":("Raised A","Raise the upper arms 10° and add 4° at the elbows. Same turn and spread as Open hands."),
    "wide":("T pose","Arms nearly horizontal. Stock hand orientation relative to the forearm, with fingers spread.")
}
LABELS=("Front","L 45","Left","L 135","Rear","R 135","Right","R 45","High","Low","Low L","Low R","Top L","Top R")
OUT=bank.ROOT/".cache/body83/front"


def targets(xyz,angle,width):
    v,t,_,_,parts=study.source()
    c,q,_,_=study.scene(xyz,angle,width)
    boxes={}
    def add(name,p,margin):
        mn,mx=p.min(0),p.max(0)
        x,y,_=(mn+mx)/2
        span=max(float((mx-mn)[:2].max())*margin,c.scale*.8)
        boxes[name]=[round(float(a),2) for a in (x,y,span)]
    for side,key in zip(("Right","Left"),("Hand","Other hand")):
        add(key,q[t[parts[side]].ravel()],1.42)
    add("Face",q[v[:,1]>6.05],1.2)
    add("Cheek",q[t[parts["chin"]].ravel()],2.4)
    add("Feet",q[v[:,1]<-7.25],1.2)
    for name,bounds in [("Torso",(.2,.52)),("Waist",(.31,.47)),("Hips",(.405,.585))]:
        rest=v[t].mean(axis=1)
        level=(v[:,1].max()-rest[:,1])/np.ptp(v[:,1])
        ids=(level>=bounds[0])&(level<bounds[1])&~parts["arm"]
        add(name,q[t[ids].ravel()],1.24)
    return boxes


def publish(cache,name):
    label,note=POSES[name]
    spec=study.POSES[name]
    body=study.body(*spec)
    summary,seen=study.visibility(body[0],whole=True)
    level=list(study.VIEWS)[:8]
    sets={"Level 8":level,"Original 10":list(study.VIEWS),
          "Tilted 10":[level[i] for i in [0,1,2,4,6,7]]+list(study.EXTRA),
          "Tilted 12":[*level,*study.EXTRA]}
    measures={k:summary(v) for k,v in sets.items()}
    counts={c:np.sum([seen[k] for k in sets[n]],axis=0) for c,n in
            [("baseTen","Original 10"),("tiltTen","Tilted 10"),("tiltTwelve","Tilted 12")]}
    frames={}
    for (key,angle),caption in zip(study.ANGLES.items(),LABELS,strict=True):
        coverage=counts.copy()
        color,grey,box=layers(body,angle,coverage=coverage)
        thumb=Image.fromarray(color)
        thumb.thumbnail((100,150),Image.Resampling.LANCZOS)
        images={"colour":bank.image(cache,color),"guide":bank.image(cache,grey)}
        images.update({k:bank.image(cache,p) for k,p in coverage.items()})
        h,w=color.shape[:2]
        data=study.view(body,angle)[0]
        frames[caption]=dict(images=images,thumb=bank.image(cache,np.asarray(thumb)),
                             box=box,size=[w,h],crop=[0,0,w,h],angle=angle,occlusion=data,
                             poseTargets=targets(body[0],angle,w),note=note)
    row=dict(name="orla",role="scan-"+name,kind="body",h3Study=label,frames=frames,
             views=list(frames),inputs={"pose":spec},stats=measures,finding=note,
             scanPose={"key":name,"order":list(sets),"sets":sets})
    return cache.blob(bank.encode(row),"json").split(".")[0]


def run():
    cache=bank.Cache(bank.BANK,False)
    refs={k:publish(cache,k) for k in POSES}
    index={v:POSES[k][0] for k,v in refs.items()}
    poses=cache.blob(bank.encode(dict(poses=index)),"json").split(".")[0]
    def link(a,b,region="Fit",u="Left",v=None,**extra):
        d=dict(poses=poses,a=refs[a],b=refs[b],region=region,u=u,v=v or u,**extra)
        if v:
            d["free"]=1
        return URL+"&"+urlencode(d)
    urls={"original":link("straight","stock"),"open":link("stock","open","Hand","Front"),
          "front":link("stock","open","Fit","Front"),"side":link("open","raised","Torso"),
          "wide":link("open","wide","Fit","Front"),"below":link("open","open","Fit","Low L","Low R"),
          "chin":link("open","open","Cheek","Low","Low R"),
          "gaps":link("open","open","Hand","Low L","Low R"),
          "crown":link("open","open","Face","Top L",l="baseTen",r="tiltTwelve"),
          "jaw":link("open","open","Cheek","Low L",l="baseTen",r="tiltTwelve"),
          "hand":link("open","open","Hand","Front",l="tiltTen",r="tiltTwelve"),
          "soles":link("open","open","Feet","Low L",l="baseTen",r="tiltTwelve")}
    atomic(OUT/"pose-review.json",bank.encode(dict(refs=refs,urls=urls,poses=poses)))
    for k,url in urls.items():
        print(k,url)


if __name__=="__main__":
    run()
