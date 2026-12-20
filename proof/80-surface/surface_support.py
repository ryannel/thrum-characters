"""Identify the surface area actually sampled by each camera in a neutral GLB.

Unlike a per-pixel score, the unit here is a physical triangle. An observation
means at least one z-buffer sample of a triangle on a valid reference pixel.
A majority is descriptive only. No fit or image acceptance uses these groups.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from assessment import CACHE_ROOT,HERE,ROOT,name,read,sha,require,verify_mesh
sys.path[:0]=[str(ROOT/"pipeline"),str(CACHE_ROOT/"deps")]


def area(v,t):
    result=np.empty(len(t))
    for start in range(0,len(t),150000):
        tri=t[start:start+150000]
        a,b,c=np.float64(v[tri.T])
        result[start:start+len(tri)] = .5*np.linalg.norm(np.cross(b-a,c-a),axis=1)
    return result


def partitions(size,seen,observed,confirmed,names):
    """Count every fitted triangle exactly once, including unseen surfaces."""
    if seen.shape!=observed.shape or seen.shape!=confirmed.shape or seen.shape!=(len(names),len(size)):
        raise ValueError("Incompatible incidence tables")
    if len(set(names))!=len(names) or (confirmed&~observed).any() or (observed&~seen).any():
        raise ValueError("Inconsistent sample assignment")
    observed_count=observed.sum(0)
    good=confirmed.sum(0)
    test={
        "noCameraSample":~seen.any(0),
        "noPairedMeasurement":seen.any(0)&(observed_count==0),
        "noMajorityAgreement":(observed_count>0)&(good==0),
        "oneAgreeingCamera":good==1,
        "severalAgreeingCameras":good>=2
    }
    assigned={k:float(size[m].sum()) for k,m in test.items()}
    require(np.isclose(sum(assigned.values()),size.sum()),"Surface area is unaccounted for")
    used=np.zeros(len(size),bool)
    by={}
    for i,k in enumerate(names):
        sensor=observed[i]
        by[k]=dict(
            projected=float(size[seen[i]].sum()),
            measured=float(size[sensor].sum()),
            firstInOrder=float(size[sensor&~used].sum()),
            exclusive=float(size[sensor&(observed_count==1)].sum()),
            agrees=float(size[confirmed[i]].sum()),
            onlyAgreement=float(size[confirmed[i]&(good==1)].sum()),
            anotherViewDisagrees=float(size[confirmed[i]&(good<observed_count)].sum()))
        used|=sensor
    require(np.isclose(sum(x["firstInOrder"] for x in by.values()),size[used].sum()),
            "Inconsistent incremental visibility")
    return dict(total=float(size.sum()),anyMeasurement=float(size[used].sum()),groups=assigned,byView=by)


def classify(hit,valid,agrees,n):
    """Never include the removable closure, a miss, or a more distant hit."""
    skin=(hit>=0)&(hit<n)
    sample=skin&valid
    inliers=sample&agrees
    def counts(mask):
        return np.bincount(hit[mask],minlength=n)
    rays=counts(skin)
    measured=counts(sample)
    support=counts(inliers)
    return (rays>0,measured>0,2*support>measured)


def sensor(cache,case,card,k,folder):
    from depth.camera import Camera
    from depth.section import Sensor,Portrait
    rec=card['cameras'][k]
    cam=(Sensor if 'aspect' in rec else Portrait if 'center' in rec else Camera)(**rec)
    audit=read(folder/f"native-{k}.json")
    file=cache/"native"/(k+".npz")
    require(audit['camera']==rec and audit['export']==card['key'] and
            audit['source']==sha(file) and audit['view']==k and
            audit['depthCalibration']==card['range'][k] and audit['neutralGlb']==card['neutralGlb'],
            "Comparison mismatch")
    with np.load(file,allow_pickle=False) as m:
        domain=m['domain']
        vd=domain&m['valid']
        vn=domain&m['normalValid']
        raw=m['normal']
    with np.load(cache/case/(k+"-decoded.npz"),allow_pickle=False) as m:
        require(m['pack']==audit['source'],"Unrelated depth")
        scaling=card['range'][k]
        from bearing import calibrated
        depth=calibrated(m['raw'], scaling)
    require(np.isfinite(depth[vd]).all(),"Missing depth")
    return cam,domain,vd,vn,depth,raw,audit


def one_view(cache,case,card,k,folder,v,t,n,last):
    from depth.section import raster_camera
    from raster import interp
    cam,domain,vd,vn,depth,raw,audit=sensor(cache,case,card,k,folder)
    valid=vd&vn
    valid_d=audit['rays']['agreement']['depth']['tolerance']
    cos_boundary=np.cos(np.radians(audit['rays']['angle10']['tolerance']))
    screen=np.float32(cam.project(v))
    hit,b,z=raster_camera(cam,screen,t,*valid.shape[::-1],exterior_only=card['exteriorOnly'])
    # Use the actual normals stored in the GLB and the unmodified normal pixels.
    direction=np.float32(n@cam.R.T)
    ok=np.zeros(hit.shape,bool)
    for i in range(0,len(hit),128):
        r=slice(i,i+128)
        m=valid[r]&(hit[r]>=0)&(hit[r]<last)
        if not m.any():continue
        model=interp(direction,t,hit[r][m],b[r][m])
        reference=(raw[r][m].astype('f')-127.5)/np.float32([-127.5,127.5,127.5])
        product=np.einsum('ij,ij->i',model,reference)
        test=product>=cos_boundary*np.linalg.norm(model,axis=1)*np.linalg.norm(reference,axis=1)
        ok[r][m]=test&(np.abs(z[r][m]-depth[r][m])<=valid_d)
    return classify(hit,valid,ok,last)


def analyse(case,seed,tag,out):
    from clay.neutral_export import read as load
    from depth.shell.turns import bends
    cache=CACHE_ROOT/"sheets"/case/f"{seed}-clean"
    folder=cache/f"{tag}-10"/"sculpt"
    stamp,card=verify_mesh(cache,folder,case,seed,10)
    v,t,n=load(folder/"head.glb")
    last=card['baseDisk']['triangles']
    viewed=[one_view(cache,case,card,k,folder,v,t,n,last) for k in card['used']]
    seen,measured,agree=(np.stack(items) for items in zip(*viewed))
    size=area(v,t)
    table=partitions(size[:last],seen,measured,agree,card['used'])
    main=[k in ('front','left','right','rear') for k in card['used']]
    added=measured.any(0)&~measured[main].any(0)
    sharp=bends(v,t)[:last]<0.
    summary=dict(person=case,solver=card['solverKey'],export=card['key'],sheet=card['sheet'],
                 glb=card['neutralGlb']['sha256'],calibration=stamp['calibrationHash'],
                 areaUnits="model mm²",inferredClosure=float(size[last:].sum()),
                 beyondCardinal=float(size[:last][added].sum()),
                 steepTriangles=int(sharp.sum()),steepArea=float(size[:last][sharp].sum()),
                 steepWithoutAgreement=float(size[:last][sharp&~agree.any(0)].sum()),
                 **table)
    out.mkdir(exist_ok=True,parents=True)
    (out/(case+".json")).write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(case,card['key'],'area',round(table['total']), 'paired',round(table['anyMeasurement']),
          'extra',round(summary['beyondCardinal']),'steep',summary['steepTriangles'],flush=True)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('people',nargs='+',type=name)
    p.add_argument('--seed',type=int,default=137)
    p.add_argument('--tag',type=name,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    for person in args.people:
        analyse(person,args.seed,args.tag,args.out)


