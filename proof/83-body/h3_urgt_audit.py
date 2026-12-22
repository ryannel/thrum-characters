"""On the identical Orla front, compare equal rays, wider checks and moved seams."""
import argparse
import gc
import json

import numpy as np
from PIL import Image

import h3_capture_samples as samples
import h3_capture_checks as controls
import h3_urgt_review as view
from h3_front_observe import angle, distribution, unit
from h3_front_resolution import summary
from h3_local import sample
from h3_urgt_review import src, run, pair, grid, area, resize, interior, silhouette, exclude

PIN=src.HERE/"urgt-audit.json"


def nano():
    if pair.nano.results()["status"]!="received":
        raise ValueError("Check saved Nano sheet")
    with Image.open(pair.nano.BANK/"sheet/image.png") as im:
        depth, normal=pair.split(np.asarray(im))
    valid=pair.obj_mask(depth,12)&pair.obj_mask(normal,32)
    return depth.mean(axis=2,dtype=np.float32)/pair.LEVELS_PER_M, (normal.astype("f")/127.5-1)*pair.MIRROR, valid


def smaller(z,n,good):
    return area(z), area(n), area(~good)==0


def equal_grid(observations,rgb):
    mask=silhouette(rgb)
    base=resize(mask,pair.COMMON[::-1])
    safe=resize(interior(mask,8)&~exclude(rgb),base.shape)
    scale=float(np.ptp(np.nonzero(mask)[0])*len(base)/(len(rgb)*pair.HEIGHT_M))
    radius=max(2,round(.008*scale))
    domain=safe&interior(base,radius)
    shared=domain.copy()
    fields={}
    for name,(z,n,good) in observations.items():
        valid=interior(good&base,radius)&domain
        shared&=valid
        fields[name]=dict(missing=int((domain&~valid).sum()))
    y,x=np.nonzero(shared)
    for name,(z,n,good) in observations.items():
        fields[name].update(pair.agreement(z,y,x,n[y,x],scale,radius))
    return dict(possible=int(domain.sum()),shared=len(y),fields=fields)


def margins(config,shape):
    """Integer positions of edges where the number of predictions changes."""
    for key,span,width in zip(("x","y"),config["box"],shape[::-1]):
        # Boundary between columns i-1 and i, or between rows i-1 and i.
        lines=np.unique(np.r_[config[key][1:],np.asarray(config[key][:-1])+span])
        if lines[0]<10 or lines[-1]+10>=width:
            raise ValueError("Boundary too near the image edge")
        yield key,lines


def seam_probe(fields, config, clear):
    """Same edge on both predictions. Compare to paired neighbours 8 px away."""
    positions={}
    for key,lines in margins(config,clear.shape):
        mask=clear if key=="x" else clear.T
        y,i=np.nonzero(mask[:,lines])
        x=lines[i]
        take=np.logical_and.reduce([mask[y,x+off] for off in (-9,-8,-1,7,8)])
        y,x=y[take],x[take]
        positions[key]=(y,x)
    result={}
    for name,(z,n) in fields.items():
        parts=[]
        for key,(y,x) in positions.items():
            a,b=(z,n) if key=="x" else (z.T,n.transpose(1,0,2))
            def step(i):
                depth=np.abs(a[y,i]-a[y,i-1])
                turn=angle(b[y,i],b[y,i-1])
                return np.stack((depth,turn),axis=-1)
            parts.append(np.stack((step(x),(step(x-8)+step(x+8))*.5)))
        seam,near=np.concatenate(parts,axis=1)
        result[name]=dict(edge=dict(depth=summary(seam[:,0]),turn=distribution(seam[:,1])),
                          nearby=dict(depth=summary(near[:,0]),turn=distribution(near[:,1])))
    return result


def precision_checks(rgb,parameters,clear):
    """Signed controls. Reverse the correction and shift the grid independently."""
    prior,_,_=view.raw("prior")
    y,x=np.nonzero(clear[::4,::4])
    y*=4
    x*=4
    scale=float(np.ptp(np.nonzero(silhouette(rgb))[0])*len(prior)/(len(rgb)*pair.HEIGHT_M))
    result={}
    error=prior-prior.astype("f2").astype("f")
    for name in ("dense","repeat"):
        depth,normals,_=view.raw(name)
        cal=parameters[name]
        n=normals[y,x]*np.array(cal["signs"],"f")
        changes={}
        for label,sign in (("original",0),("restore",1),("reverse",-1)):
            adjusted=depth+sign*error
            z=adjusted*cal["scale"]+cal["bias"]
            changes[label]=pair.agreement(z,y,x,n,scale,round(scale*.008))
        result[name]=dict(change=summary(error[y,x]*cal["scale"]),tests=changes)
    return result


def compare_grids(rgb, parameters):
    fields={}
    for name in ("dense","repeat"):
        depth,normals,_=view.raw(name)
        cal=parameters[name]
        # Relative depth may have a separate global scale. Rotation is the
        # same signed coordinate change, so the raw normal dot product suffices.
        fields[name]=(depth*cal["scale"]+cal["bias"],normals)
    clear=resize(interior(silhouette(rgb),12)&~exclude(rgb),view.SIZE[::-1])
    result={name:seam_probe(fields,grid(name),clear) for name in fields}
    (z,n),(other,second)=fields.values()
    y,x=np.nonzero(clear[::4,::4])
    y*=4
    x*=4
    result["overall"]=dict(depth=summary(z[y,x]-other[y,x]),turn=distribution(angle(n[y,x],second[y,x])))
    del z,n,other,second,fields
    result["precision"]=precision_checks(rgb,parameters,clear)
    return result


def controls_for(pins):
    base=src.RAW/run.SOURCE.parent.name
    plan=samples.plan(base,pins["image.png"],pins["fields.npz"])
    token=samples.verify(base/"samples",plan)
    with np.load(base/"samples/samples.npz",allow_pickle=False) as arrays:
        return token,{part:controls.prepare(base,arrays,plan,part) for part in controls.REGIONS}


def checks(n,good,test):
    predicted=unit(sample(n,test.box,test.mask.shape,view.SIZE))
    seen=sample(good.astype("uint8"),test.box,test.mask.shape,view.SIZE)>0
    return test.score(predicted,seen)


def eyelids(controls,n):
    """At fixed photo pixels, do both normal maps support the same vertical turns?"""
    measured={}
    x0,y0,x1,y1=controls.box
    for side,x,first,second in (("left",2675,847,870),("right",2976,845,869)):
        # Compare upper and lower folds and a smooth nearby forehead, at the same scale.
        by,ey=first-130,first+90
        pred=unit(sample(n,[x-5,by,x+6,ey],(220,11),view.SIZE))
        ref=unit(sample(controls.adjusted,[x-5-x0,by-y0,x+6-x0,ey-y0],(220,11),(x1-x0,y1-y0)))
        results={}
        for label,y in (("upper",first),("lower",second),("forehead",first-102)):
            loc=y-by
            def change(field):
                return field[loc+6]-field[loc-6]
            a,b=change(pred),change(ref)
            denom=np.linalg.norm(a)*np.linalg.norm(b)
            cosine=float(np.sum(a*b)/denom) if denom>1.e-10 else 0.
            def turn(field):
                return round(float(np.median(angle(field[loc+6],field[loc-6]))),4)
            results[label]=dict(centre=[x,y],cosine=round(cosine,5),predicted=turn(pred),reference=turn(ref))
        measured[side]=results
    return measured


def audit():
    v,rgb,pins=view.source()
    token,windows=controls_for(pins)
    data,comparisons,cal={},{},{}
    for name in (*view.METHODS,"nano"):
        if name=="nano":
            z,n,good=nano()
        else:
            z,n,good,meta=view.fields(name,v,rgb)
            if name in ("dense","repeat"):
                cal[name]=meta["calibration"]
        # The photo silhouette is the common availability mask. For URGT all
        # input pixels exist. A visual mask must never remove a bad prediction.
        if name not in ("nano","offset","sapiens"):
            good=np.ones(z.shape,bool)
        data[name]=smaller(z,n,good)
        scores={part:checks(n,good,window) for part,window in windows.items()}
        scores["eyes"]=eyelids(windows["head"],n)
        comparisons[name]=scores
        print(name,[(k,scores[k]["aligned"]["median"],scores[k]["detail"]["long"]["cosine"])
                    for k in windows],flush=True)
        del z,n,good
        gc.collect()
    return dict(image=run.IMAGE,samples=token,review=src.read(view.PIN)["index"],
                alignments={k:v.rotation for k,v in windows.items()},windows=comparisons,
                equal=equal_grid(data,rgb),shift=compare_grids(rgb,cal))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result=audit()
    if args.check and result!=src.read(PIN):
        raise ValueError("Changed response on registered geometry checks")
    (run.HOME/"audit.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print("Equal rays",result["equal"]["shared"],"grid sensitivity",result["shift"]["overall"])
