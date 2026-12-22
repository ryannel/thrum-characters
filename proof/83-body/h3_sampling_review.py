"""Show the four-edge front measured through the original colour camera.

Only the reference display changes. The archive, mesh, quality report and
registered observations are immutable. Never use simulated images as inputs.
"""
import argparse
import numpy as np
from h3_front_observe import front,angle,HERE,RUN,atomic,read,digest,encode
from h3_front_maps import attach,bank,PHOTO
import h3_front_footprint as audit

PIN=HERE/"front-sampling-maps.json"


def display(valid,delta,degrees):
    """Fixed colours at the existing tolerance levels on every image."""
    if (valid.dtype!=bool or delta.shape!=valid.shape or degrees.shape!=valid.shape
            or not np.isfinite(delta[valid]).all() or not np.isfinite(degrees[valid]).all()):
        raise ValueError("Check error grid")
    depth=np.zeros((*valid.shape,3),np.uint8)
    normal=depth.copy()
    # Increasing intensities mark cuts at 1, 5 and 20 mm or 5, 10 and 25 degrees.
    depth[valid]=[36,63,69]
    for cut,up,down in [(.001,[106,62,69],[73,61,103]),
                        (.005,[180,78,71],[115,92,190]),(.020,[255,121,92],[187,148,255])]:
        depth[valid&(delta>cut)]=up
        depth[valid&(delta<-cut)]=down
    normal[valid]=[36,63,69]
    for cut,ink in [(5,[96,86,59]),(10,[174,131,46]),(25,[255,210,72])]:
        normal[valid&(degrees>cut)]=ink
    return depth,normal


def publish():
    fields={}
    data=audit.report(fields)
    if data!=read(audit.PIN):
        raise ValueError("Check forward simulation")
    pin=read(audit.BASE)["review"]
    if pin["report"]!=data["source"]:
        raise ValueError("Different capture")
    v=front().view
    cache=bank.Cache(bank.BANK,False)
    rows={}
    z,n,low,low_n=(fields[k] for k in ("z","n","patch","normal"))
    if not fields["seen"][v.valid].all():
        raise ValueError("Display every measured ray")
    def add(key,label,short,note,source,target,expected):
        a,b=source
        c,d=target
        mask=v.valid
        delta=a.astype(float)-c
        turn=np.zeros(mask.shape)
        turn[mask]=angle(b[mask],d[mask])
        if (int((np.abs(delta[mask])>.020).sum())!=expected["mm20"] or
                int((turn[mask]>25).sum())!=expected["deg25"]):
            raise ValueError("Different depth or normal comparison")
        depth,normals=display(mask,delta,turn)
        h,w=mask.shape
        rows[key]=dict(width=w,height=h,label=label,short=short,note=note,
                images=dict(depth=bank.image(cache,depth),normal=bank.image(cache,normals)),
                detail={"Compared rays":f'{expected["n"]:,}',"Depth >20 mm":str(expected["mm20"]),
                        "Normal >25°":str(expected["deg25"]),"Depth · median":f'{expected["mm"][0]} mm',
                        "Normal · median":f'{expected["deg"][0]}°'})
    reference=(v.z,v.normal)
    direct=(z,n)
    sensor=(low,low_n)
    sampled=data["rows"]["4"]["registered"]["full"]
    add("observed","Original error","Four edges","Visible triangles against the original registered targets.",
        direct,reference,data["rows"]["direct"]["full"]["raw"])
    add("self","Sampling only","Same mesh","Compare this mesh with its own samples taken on the predictor grid and registered back.",
        direct,sensor,sampled["self"])
    add("matched","Matched grid","Model check","Compare the resampled mesh with the original registered targets. The original gate stays fixed.",
        sensor,reference,sampled["raw"])
    panel=dict(source=PHOTO,order=list(rows),items=rows,
               residual=dict(method="folds",build=data["build"]),
               explanation="The four-edge mesh is sampled directly, then through a 682 × 1,023 grid with 16 samples per pixel and registered back. Depth bands are 1, 5 and 20 mm. Angle bands are 5, 10 and 25°. Brighter colours mark larger errors. Black lies outside the measured area. This is a sampling test on one mesh.")
    return dict(schema=1,measurement=digest(audit.PIN),review=attach(pin,panel))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    evidence=publish()
    if args.check:
        if evidence!=read(PIN):
            raise ValueError("Changed sampling review")
    else:
        atomic(RUN/PIN.name,encode(evidence))
    print("http://127.0.0.1:5204/sculpt/?walk="+evidence["review"]["report"]+
          "&run=folds&page=inputs&sensor=self&peer=depth&against=observed&field=depth")
