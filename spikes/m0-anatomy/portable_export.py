"""Package the independently sampled head and body controls. No Blender exporter scripts."""
from __future__ import annotations

import json
import subprocess
import numpy as np
import bpy
from portable_model import Bridge, CATALOG, TRACKS, CLIP_LENGTH, DEST
from portable_glb import GLB
from study import dump
from trial import HERE, ROOT
from thrum_pipeline.verify import audit_glb_structure


def knots(raw,pos_error,normal_error,anchors=()):
    """Endpoint-exact nonnegative drivers for the contact areas.

    Interpolate two actual sculpt states at a time. Avoid cancellation of
    dozens of tiny displacements at a fully closed eye in metre coordinates.
    """
    count=len(raw)
    raw=raw.copy()
    # Remove sub-micron float chatter from unaffected points in a library.
    raw[:,np.max(abs(raw[:,:,:3]),axis=(0,2))<.00000010,:3]=0.
    raw[:,np.max(abs(raw[:,:,3:]),axis=(0,2))<.000030,3:]=0.
    active=np.flatnonzero(np.max(abs(raw),axis=(0,2))>0)
    if not len(active):return [],np.empty((count,0)),dict(rank=0,keys=0)
    scale=np.array([1000/pos_error]*3+[1/normal_error]*3)
    values=raw[:,active]*scale
    indices=sorted(set([0,count-1,*anchors]))
    todo=list(zip(indices,indices[1:]))
    while todo:
        start,end=todo.pop()
        if end<start+2:continue
        phase=np.arange(1,end-start)[:,None,None]/(end-start)
        err=values[start+1:end]-(1-phase)*values[start]-phase*values[end]
        peak=np.linalg.norm(err.reshape(len(err),-1,3),axis=2).max(1)
        if peak.max()>.93:
            i=start+1+int(np.argmax(peak))
            indices.append(i)
            todo.extend([(start,i),(i,end)])
    indices.sort()
    weights=np.stack([np.interp(np.arange(count),indices,c) for c in np.eye(len(indices))],1)
    # Keep a single copy of each attained driver. Drop an idle zero key.
    basis=[]
    lookup={}
    coef=np.zeros_like(weights)
    retained=[]
    for j,i in enumerate(indices):
        x=raw[i].astype('f')
        if not x.any():continue
        code=x.tobytes()
        if code not in lookup:
            lookup[code]=len(basis)
            basis.append(x)
            retained.append(i)
        coef[:,lookup[code]]+=weights[:,j]
    coef=coef[:,:len(basis)]
    if not len(basis):return [],coef,dict(rank=0,keys=0)
    basis=np.stack(basis)
    error=raw.reshape(count,-1)-coef@basis.reshape(len(basis),-1)
    ep,en=np.linalg.norm(error.reshape(count,-1,2,3),axis=-1).max((0,1))
    if ep*1000>pos_error or en>normal_error:raise ValueError('Pose interpolation lost precision')
    return basis,coef,dict(keys=len(basis),peak_mm=ep*1000,peak_normal=en,
                          active=len(active),source_ticks=retained)


def compress(raw,position_mm=.00015,normal_error=.002):
    """Time PCA with measured per-vertex bounds on displacement and normal.

    All sliders are within [0,1]. Keep the uncombined source coefficients
    for each library, so a new performance can change tempo and pairing.
    """
    steps,n,_=raw.shape
    scale=np.array([1000/position_mm]*3+[1/normal_error]*3)
    raw=raw*scale
    active=np.flatnonzero(abs(raw).max((0,2))>.018)
    if not len(active):
        return [],np.empty((steps,0)),dict(rank=0)
    x=raw[:,active].reshape(steps,-1)
    lam,u=np.linalg.eigh(x@x.T)
    codes=u[:,::-1]
    codes/=np.max(abs(codes),axis=0)
    basis=(codes.T@x)/(codes*codes).sum(0)[:,None]
    lo,hi=0,len(codes)
    def maximum(k):
        difference=x-codes[:,:k]@basis[:k]
        return np.linalg.norm(difference.reshape(steps,-1,2,3),axis=-1).max((0,1))
    while lo<hi:
        mid=(lo+hi)//2
        if maximum(mid).max()<=.94:hi=mid
        else:lo=mid+1
    k=hi
    dp,dn=maximum(k)
    if max(dp,dn)>1:raise ValueError('Lossy portable basis')
    # A stock Blender import clamped negative values on some action slots
    # when another track was inactive there. Shift the fitted interval with
    # one explicit offset key per library, preserving neutral at all-zero.
    c=codes[:,:k]
    minimum=np.minimum(c.min(0),0.)
    extent=np.maximum(c.max(0),0.)-minimum
    coeff=(c-minimum)/extent
    shape=basis[:k]*extent[:,None]
    if np.any(minimum<0):
        coeff=np.c_[np.ones(steps),coeff]
        shape=np.vstack([minimum@basis[:k],shape])
    vectors=np.zeros((len(shape),n,6),dtype='f')
    vectors[:,active]=shape.reshape(len(shape),len(active),6)/scale
    return vectors,coeff,dict(rank=k,keys=len(shape),peak_mm=dp*position_mm,
                              peak_normal=dn*normal_error,active=len(active))


def closing_blink(raw,blink):
    """Use one real key at full closure, with its approach and release.

    Blender stores absolute key coordinates. Avoid summing small changes at
    metre-scale origins when two lids need exactly the same material point.
    """
    exact=blink>=.5
    closed=np.linalg.norm(raw[:,:,:3]-raw[30,:,:3],axis=2).max(1)*1000 < .00025
    vector,coeff,meta=compress(raw[~exact],.016,.03)
    if not len(vector):return [],np.empty((len(raw),0)),meta
    anchors=np.flatnonzero(exact & ~closed).tolist()+[30]
    w=np.zeros((len(raw),len(vector)+len(anchors)))
    w[~exact,:len(vector)]=coeff
    for j,i in enumerate(anchors):
        if i==30:w[closed,len(vector)+j]=1.
        else:w[i,len(vector)+j]=1.
    meta.update(keys=w.shape[1],contact_ticks=anchors)
    return np.concatenate([vector,raw[anchors].astype('f')]),w,meta


def validate(path):
    report=audit_glb_structure(path,uv_tolerance=0.)
    dump(DEST/'structure.json',report)
    proc=subprocess.run(['node',str(HERE/'validate.cjs'),str(path)],cwd=ROOT,
                        text=True,capture_output=True,check=True)
    spec=json.loads(proc.stdout)
    dump(DEST/'khronos.json',spec)
    issues=spec['issues']
    print('Structure',report['passed'],report['total_vertices'],'split vertices',report['file_size_mb'],
          'MiB, errors',issues['numErrors'],'warnings',issues['numWarnings'],flush=True)
    if not report['passed'] or issues['numErrors']:
        raise RuntimeError([report['reasons'],issues['messages'][:2]])
    return report


def export():
    DEST.mkdir(parents=True,exist_ok=True)
    model=Bridge()
    model.test_rigid()
    profile=model.inventory()
    pack=GLB(model)
    keys={k:[] for k in model.parts}
    stats={}
    lookup={}
    for library in CATALOG:
        for part,raw in model.isolated(library):
            if library in ('Reach','Twist'):
                basis,coef,report=compress(raw,.030,normal_error=.042)
            elif library=='Blink' and part=='Body':
                a,b=CATALOG[library]
                blink=np.array([v['score']['blink'] for v in model.head.frames[a:b+1]])
                basis,coef,report=closing_blink(raw,blink)
            else:
                basis,coef,report=compress(raw,.085 if part=='Body' else .005,.05)
            offset=len(keys[part])
            keys[part].extend((f'{library}.{i+1:02d}',v) for i,v in enumerate(basis))
            lookup[part,library]=(offset,coef)
            stats.setdefault(part,{})[library]=report
            print(part,library,report,flush=True)
            del raw
    for part,obj in model.parts.items():
        pack.mesh(part,obj,keys[part])
    for name,(b,h) in TRACKS.items():
        samples=np.stack([model.sample(CATALOG[b][0]+i,CATALOG[h][0]+i)[0] for i in range(CLIP_LENGTH)])
        weights={}
        for part,rows in keys.items():
            w=np.zeros((CLIP_LENGTH,len(rows)))
            for lib in (b,h):
                if (part,lib) in lookup:
                    offset,c=lookup[part,lib]
                    w[:,offset:offset+c.shape[1]]=c
            weights[part]=w
        pack.motion(name,samples,weights)
    path=DEST/'mara.glb'
    pack.write(path)
    profile.update(libraries=CATALOG,animations=TRACKS,fit=stats,
        keys={k:[tag for tag,_ in v] for k,v in keys.items()})
    dump(DEST/'inventory.json',profile)
    validate(path)
    bpy.ops.wm.read_factory_settings(use_empty=True)


if __name__=='__main__':export()

