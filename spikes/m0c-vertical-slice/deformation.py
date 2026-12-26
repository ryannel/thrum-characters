"""Contract gates on every material triangle, every sample, before and after export."""
from dataclasses import asdict
from types import SimpleNamespace
import gzip, json, time, sys, subprocess
import numpy as np
import bpy
from foundation import CACHE,OUT,SCHEMA,NAMES,PARENT,Z,ORIGIN,Rotation,volume,norm,unit,sha,dump
from asset import Asset,PARTS,MASTER,RUNTIME
from score import PERFORM,REPLACE,LENGTHS
from kinematics import skin
from playback import Playback
from study import region_map
from body.replay import regions
from body.differential import transported
from body.integrity import tree,crossings as nonadjacent
from head_audit import crossings
from thrum_pipeline.verify import evaluate_deformation_gate

STAGES=('post_corrective','evaluated_runtime')
def classify(a):
    # Apply the M0-B regional windows in the source coordinate frames.
    p=a.parts['Body']
    rig=SimpleNamespace(source=p,h=np.ptp(p.v[:,1]),weights=p.w,names=NAMES,
                        j={n:a.bind[i,:3,3] for i,n in enumerate(NAMES)})
    original=Playback('ict','mara')
    first=2*a.cage['face_q'][0]
    last=2*a.cage['neck_q'][0]
    labels=np.full(len(p.t),'neck',dtype='U10')
    labels[:first]=''
    lookup={tuple(t):idx for idx,t in enumerate(p.t[:first])}
    for reg,ts in regions(rig,p.t[:first]).items():
        labels[[lookup[tuple(t)] for t in ts]]=reg
    face=(p.v-ORIGIN)@Z[:3,:3].T*1000
    face_ids=region_map({'Body':(face,p.t[first:last])},original.landmarks,original.eyes)
    for reg,ids in face_ids['Body'].items():labels[first+ids]=reg
    assert (labels!='').all() and (labels[first:last]!='neck').all()
    groups={k:v for k,v in original.groups.items() if k!='Body'}
    groups['Body']={str(r):np.flatnonzero(labels==r) for r in np.unique(labels)}
    groups['Garment']={'body':np.arange(len(a.parts['Garment'].t))}
    groups['Hair']={'face':np.arange(len(a.parts['Hair'].t))}
    for k,p in a.parts.items():
        assert np.array_equal(np.sort(np.concatenate(list(groups[k].values()))),np.arange(len(p.t)))
    return groups

def contacts(pos,parts):
    # Skin self contact, oral inserts, lids and eyeballs use M0-B's strict
    # transversal test. Cloth versus skin uses the full raw BVH overlap set.
    cuts,trees=crossings({k:pos[k]*1000. for k in SCHEMA['parts']},parts)
    suit=tree(pos['Garment'],parts['Garment'][1])
    hair=tree(pos['Hair'],parts['Hair'][1])
    self_hits=nonadjacent(pos['Garment'],parts['Garment'][1],suit)
    return dict(garment_skin=len(trees['Body'].overlap(suit)),garment_self=len(self_hits),
                hair_skin=len(trees['Body'].overlap(hair)),strict={k:len(v) for k,v in cuts.items()})

def partition(points,lengths):
    return dict(zip(PARTS,np.split(points,np.cumsum(lengths)[:-1])))

def block(name,start,stop):
    t0=time.monotonic()
    a=Asset()
    groups=classify(a)
    data=dict(np.load(CACHE/'imported.npz'))
    raw=np.load(CACHE/'playback.npz')
    meta=json.loads((OUT/'readback.json').read_text())
    assert meta['glb']==sha(RUNTIME) and meta['master']==sha(MASTER)==str(raw['hash'])
    assert meta['clips'][name]['split_mm']==0
    base={k:raw[k+'.rest'] for k in PARTS}
    parts={k:(base[k],p.t) for k,p in a.parts.items()}
    active={k:np.flatnonzero(p.w.max(0)>0) for k,p in a.parts.items()}
    reference=np.load(CACHE/(name+'.master.npy'),mmap_mode='r')
    runtime=np.load(CACHE/(name+'.runtime.npy'),mmap_mode='r')
    projected=data[name+'.world']@np.linalg.inv(data['bind'])
    body=a.parts['Body']
    vol0=volume(base['Body'],body.t)
    receipts=json.loads((CACHE/(name+'.readback.json')).read_text())
    with open(CACHE/f'gate-{name}-{start}.jsonl','w') as stream:
        for f in range(start,stop):
            output={'clip':name,'frame':f,'readback':receipts[f]}
            q=Rotation.from_matrix(projected[f,:,:3,:3]).as_quat()
            for i,parent in enumerate(PARENT):
                if parent>=0 and q[i]@q[parent]<0:q[i]*=-1
            # The reference frame comes from the rig alone, never the evaluated normals.
            rot={}
            for k,p in a.parts.items():
                if len(active[k])==1:
                    rot[k]=Rotation.from_quat(q[active[k][0]]).as_matrix()
                else:rot[k]=transported(unit(p.w@q),p.t)
            for s in STAGES:
                reload=s==STAGES[1]
                pos=partition(runtime[f],[len(data[k+'.v']) for k in PARTS]) if reload else \
                    partition(reference[f],[len(base[k]) for k in PARTS])
                gates=[]
                for k,p in a.parts.items():
                    v=data[k+'.v'] if reload else base[k]
                    t=data[k+'.t'] if reload else p.t
                    for region,idx in groups[k].items():
                        kw=dict(rigid_rotation=rot[k]) if rot[k].ndim==2 else dict(local_rotations=rot[k][idx])
                        result=evaluate_deformation_gate(v,pos[k],t[idx],region=region,stage=s,**kw)
                        gates.append(dict(part=k,triangles=len(idx),**asdict(result)))
                        if not result.passed:
                            print(name,f,s,k,result.reasons,flush=True)
                # Duplicate positions were checked bit-identical before reusing
                # material-point adjacency for self-intersection and signed volume.
                canon={k:pos[k][data[k+'.first']].astype(float) if reload else pos[k].astype(float) for k in PARTS}
                hits=contacts(canon,parts)
                if any(hits.values()):print(name,f,s,hits,flush=True)
                vol=volume(canon['Body'],body.t)
                output[s]=dict(gates=gates,hits=hits,volume_m3=vol,loss_percent=100*(1-vol/vol0))
            if f==0 and name==PERFORM:
                lbs=skin(base['Body'],body.w,projected[f])
                output['seated']=dict(bind_m3=vol0,lbs_loss_percent=100*(1-volume(lbs,body.t)/vol0),
                    corrected_loss_percent=output[STAGES[0]]['loss_percent'],
                    runtime_loss_percent=output[STAGES[1]]['loss_percent'])
            stream.write(json.dumps(output,separators=(',',':'),allow_nan=False)+'\n')
            if (f-start)%25==0 or f+1==stop:
                stream.flush()
                print(name,f,'of',stop-1,round(time.monotonic()-t0,1),'sec',flush=True)

def summarize(rows,stage):
    count=fail=inv=0
    totals={k:0 for k in ('garment_skin','garment_self','hair_skin','strict')}
    classes={}
    losses=[]
    for frame in rows:
        rec=frame[stage]
        losses.append(rec['loss_percent'])
        for k,v in rec['hits'].items():totals[k]+=sum(v.values()) if k=='strict' else v
        count+=len(rec['gates'])
        for r in rec['gates']:
            fail+=int(not r['passed'])
            inv+=r['inverted_triangles']
            tgt=classes.setdefault(r['region_class'],dict(triangles=0))
            tgt['triangles']+=r['triangles']
            for field in ('max_stretch','min_stretch','min_area_ratio','min_normal_dot'):
                reducer=max if field.startswith('max') else min
                tgt[field]=reducer(tgt.get(field,r[field]),r[field])
    return dict(frames=len(rows),calls=count,failed=fail,inverted_triangles=inv,hits=totals,
                max_volume_loss_percent=max(losses),regions=classes,
                passed=not (fail or inv or any(totals.values())))

def combine(jobs):
    rep={'passed':True,'clips':{}}
    with gzip.open(OUT/'deformation.jsonl.gz','wt',compresslevel=7) as log:
        for name,end in LENGTHS.items():
            rows=[]
            for act,start,stop in jobs:
                if act!=name:continue
                with open(CACHE/f'gate-{act}-{start}.jsonl') as stream:
                    for line in stream:
                        r=json.loads(line)
                        assert r['clip']==name and r['frame']==len(rows)
                        if 'seated' in r:rep['seated']=r['seated']
                        rows.append(r)
                        log.write(line)
            assert len(rows)==end+1
            clip=rep['clips'][name]={s:summarize(rows,s) for s in STAGES}
            rep['passed'] &= all(c['passed'] for c in clip.values())
            print(name,clip,flush=True)
    rep['raw_sha256']=sha(OUT/'deformation.jsonl.gz')
    dump(OUT/'deformation.json',rep)
    if not rep['passed']:raise SystemExit(1)

if __name__=='__main__':
    if len(sys.argv)>1:block(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
    else:
        jobs=[(PERFORM,0,140),(PERFORM,140,280),(PERFORM,280,421),(REPLACE,0,163)]
        workers=[subprocess.Popen([sys.executable,__file__,k,str(a),str(b)]) for k,a,b in jobs]
        status=[p.wait() for p in workers]
        assert not any(status),status
        combine(jobs)
